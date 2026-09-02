# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Print exact sigma schedule from HF Flux2 pipeline."""
import numpy as np
import math

def compute_empirical_mu(image_seq_len, num_steps):
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return a2 * image_seq_len + b2
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return a * num_steps + b

def time_shift_exp(mu, sigma, t):
    return math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0) ** sigma)

for res, seq_len in [(512, 1024), (1024, 4096)]:
    steps = 4
    mu = compute_empirical_mu(seq_len, steps)
    
    linear_sigmas = np.linspace(1.0, 1.0/steps, steps)
    shifted = [time_shift_exp(mu, 1.0, s) for s in linear_sigmas]
    shifted.append(0.0)
    
    print(f"\n=== {res}x{res} (seqLen={seq_len}, mu={mu:.4f}) ===")
    print(f"Linear sigmas: {linear_sigmas.tolist()}")
    print(f"Shifted sigmas: {[f'{s:.6f}' for s in shifted]}")
    for i in range(steps):
        dt = shifted[i+1] - shifted[i]
        t_to_denoiser = shifted[i] * 1000  # what denoiser receives as timestep*1000
        print(f"  Step {i}: sigma={shifted[i]:.6f} -> {shifted[i+1]:.6f}  dt={dt:.6f}  denoiser_t={t_to_denoiser:.1f}")

# Also check what HF scheduler produces
try:
    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    
    for res, seq_len in [(512, 1024), (1024, 4096)]:
        steps = 4
        mu = compute_empirical_mu(seq_len, steps)
        sigmas = np.linspace(1.0, 1.0/steps, steps)
        scheduler.set_timesteps(sigmas=sigmas.tolist(), mu=mu)
        
        print(f"\n=== HF Scheduler {res}x{res} ===")
        print(f"Sigmas: {scheduler.sigmas.tolist()}")
        print(f"Timesteps: {scheduler.timesteps.tolist()}")
except Exception as e:
    print(f"\nCouldn't load HF scheduler: {e}")
