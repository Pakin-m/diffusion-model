# 2D Diffusion Model

This project implements a DDPM-style diffusion model trained on a synthetic 2D distribution consisting of eight Gaussian clusters arranged in a ring.

## Overview

The model learns to generate samples from a structured 2D distribution by reversing a gradual noise process. It is designed as a compact demonstration of the core ideas behind denoising diffusion probabilistic models.

## Methods

- **Forward diffusion:** Gradually adds Gaussian noise to clean data.
- **Reverse diffusion:** Trains a neural network to predict the noise added at each timestep.
- **Sampling:** Starts from pure Gaussian noise and iteratively denoises it to generate structured samples.

## Core Diffusion Components

1. Noise schedule
2. Timestep conditioning
3. Denoising neural network
4. MSE noise-prediction objective
5. Reverse sampling loop
6. Output visualization

## Run

```bash
pip install torch matplotlib
python 2d_diffusion.py --steps 800
```

## Outputs

The script saves the following files:

- `outputs/diffusion_result.png` — comparison of real data, noisy samples, and generated samples
- `outputs/reverse_diffusion_trajectory.png` — visualization of the reverse denoising process
- `outputs/loss_curve.png` — training loss curve
- `outputs/denoiser.pt` — trained model weights

## Technical Description

The model is trained to predict the Gaussian noise `epsilon` added to a clean sample `x_0` at timestep `t`:

```text
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
```

The neural network receives the noisy sample `x_t` and timestep `t` as inputs, then predicts the noise `epsilon`. During sampling, the model starts from random Gaussian noise and repeatedly applies the learned denoising step to generate new samples.