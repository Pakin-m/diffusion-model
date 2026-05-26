import argparse
import math
import os
import random
from dataclasses import dataclass

import matplotlib.pyplot as plt
import torch
# Keep CPU training fast and predictable on small models.
torch.set_num_threads(1)
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    seed: int = 7
    steps: int = 800
    batch_size: int = 512
    diffusion_steps: int = 50
    hidden_dim: int = 64
    lr: float = 2e-3
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir: str = "outputs"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_ring_mixture(n: int, device: str) -> torch.Tensor:
    """Synthetic 2D data: 8 Gaussian blobs arranged on a ring."""
    k = 8
    angles = torch.linspace(0, 2 * math.pi, k + 1, device=device)[:-1]
    centers = torch.stack([2.0 * torch.cos(angles), 2.0 * torch.sin(angles)], dim=1)
    ids = torch.randint(0, k, (n,), device=device)
    noise = 0.12 * torch.randn(n, 2, device=device)
    return centers[ids] + noise


class TimeEmbedding(nn.Module):
    """Sinusoidal timestep embedding, like transformer position embeddings."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10_000) * torch.arange(half, device=t.device).float() / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        return emb


class Denoiser(nn.Module):
    """MLP epsilon-predictor: predicts the noise added to x_t."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.time = TimeEmbedding(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(2 + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, self.time(t)], dim=1))


class Diffusion:
    def __init__(self, T: int, device: str):
        self.T = T
        self.device = device
        self.beta = torch.linspace(1e-4, 2e-2, T, device=device)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward diffusion: x_t = sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) noise."""
        eps = torch.randn_like(x0)
        a_bar = self.alpha_bar[t].unsqueeze(1)
        xt = torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * eps
        return xt, eps

    @torch.no_grad()
    def sample(self, model: nn.Module, n: int, keep_trajectory: bool = False):
        """Reverse diffusion: start from Gaussian noise and repeatedly denoise."""
        x = torch.randn(n, 2, device=self.device)
        trajectory = []
        save_steps = set(torch.linspace(self.T - 1, 0, 8).long().tolist())

        for i in reversed(range(self.T)):
            t = torch.full((n,), i, device=self.device, dtype=torch.long)
            eps_pred = model(x, t)
            beta_t = self.beta[i]
            alpha_t = self.alpha[i]
            alpha_bar_t = self.alpha_bar[i]

            mean = (1 / torch.sqrt(alpha_t)) * (
                x - (beta_t / torch.sqrt(1 - alpha_bar_t)) * eps_pred
            )
            if i > 0:
                x = mean + torch.sqrt(beta_t) * torch.randn_like(x)
            else:
                x = mean

            if keep_trajectory and i in save_steps:
                trajectory.append((i, x.detach().cpu()))

        return (x, trajectory) if keep_trajectory else x


def train(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    set_seed(cfg.seed)

    diffusion = Diffusion(cfg.diffusion_steps, cfg.device)
    model = Denoiser(cfg.hidden_dim).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    losses = []

    for step in range(1, cfg.steps + 1):
        x0 = make_ring_mixture(cfg.batch_size, cfg.device)
        t = torch.randint(0, cfg.diffusion_steps, (cfg.batch_size,), device=cfg.device)
        xt, eps = diffusion.q_sample(x0, t)
        eps_pred = model(xt, t)
        loss = F.mse_loss(eps_pred, eps)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())

        if step % max(1, cfg.steps // 10) == 0:
            print(f"step {step:5d}/{cfg.steps} | loss {loss.item():.4f}")

    model.eval()
    real = make_ring_mixture(2000, cfg.device).detach().cpu()
    pure_noise = torch.randn(2000, 2).cpu()
    generated, trajectory = diffusion.sample(model, 2000, keep_trajectory=True)
    generated = generated.detach().cpu()

    # Main result figure
    fig = plt.figure(figsize=(12, 4))
    for idx, (title, data) in enumerate([
        ("Real training distribution", real),
        ("Start: Gaussian noise", pure_noise),
        ("Generated by learned reverse diffusion", generated),
    ]):
        ax = fig.add_subplot(1, 3, idx + 1)
        ax.scatter(data[:, 0], data[:, 1], s=4, alpha=0.55)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.out_dir, "diffusion_result.png"), dpi=180)
    plt.close(fig)

    # Reverse trajectory figure
    fig = plt.figure(figsize=(14, 7))
    for idx, (timestep, data) in enumerate(trajectory):
        ax = fig.add_subplot(2, 4, idx + 1)
        ax.scatter(data[:1000, 0], data[:1000, 1], s=3, alpha=0.5)
        ax.set_title(f"reverse step t={timestep}")
        ax.set_aspect("equal")
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.out_dir, "reverse_diffusion_trajectory.png"), dpi=180)
    plt.close(fig)

    # Loss curve
    fig = plt.figure(figsize=(7, 4))
    plt.plot(losses)
    plt.title("Training loss: noise prediction MSE")
    plt.xlabel("training step")
    plt.ylabel("MSE loss")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.out_dir, "loss_curve.png"), dpi=180)
    plt.close(fig)

    torch.save(model.state_dict(), os.path.join(cfg.out_dir, "denoiser.pt"))
    print(f"\nSaved outputs to: {os.path.abspath(cfg.out_dir)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a DDPM-style diffusion model on a synthetic 2D ring distribution."
    )
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--diffusion-steps", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-dir", type=str, default="outputs")
    args = parser.parse_args()

    if args.hidden_dim % 2 != 0:
        raise ValueError("--hidden-dim must be even for sinusoidal timestep embeddings.")

    cfg = Config(
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        diffusion_steps=args.diffusion_steps,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        out_dir=args.out_dir,
    )

    print(f"Using device: {cfg.device}")
    train(cfg)


if __name__ == "__main__":
    main()
