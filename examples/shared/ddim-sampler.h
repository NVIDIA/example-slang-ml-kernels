// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mlkl/mlkl.h>

#include <cmath>
#include <vector>

// ============================================================================
// DIFFUSION SCHEDULE
// ============================================================================

struct DiffusionSchedule
{
    std::vector<float> alphas_cumprod;
    int train_steps;

    // beta_schedule: "linear" or "scaled_linear"
    // SD 1.5 uses: steps=1000, beta_start=0.00085, beta_end=0.012, scaled_linear
    DiffusionSchedule(int steps, float beta_start, float beta_end, bool scaled_linear = false)
        : train_steps(steps)
    {
        float current_alpha_cumprod = 1.0f;

        for (int i = 0; i < steps; i++)
        {
            float t = (float)i / (steps - 1);
            float beta;

            if (scaled_linear)
            {
                float sqrt_beta =
                    std::sqrt(beta_start) + t * (std::sqrt(beta_end) - std::sqrt(beta_start));
                beta = sqrt_beta * sqrt_beta;
            }
            else
            {
                beta = beta_start + t * (beta_end - beta_start);
            }

            float alpha = 1.0f - beta;
            current_alpha_cumprod *= alpha;
            alphas_cumprod.push_back(current_alpha_cumprod);
        }
    }
};

// ============================================================================
// ROBUST DDIM SAMPLER (Clipped & Trailing Schedule)
// ============================================================================

class DDIMSampler
{
    mlkl::Context& ctx;
    mlkl::ElementType elementType;

    // Standard DDIM step kernel: x_prev = c1 * x_t + c2 * eps
    mlkl::Kernel updateKernel;

    // CFG-fused step kernel:
    // x_prev = c1 * x_t + c2 * (eps_uncond + cfg_scale * (eps_cond - eps_uncond))
    mlkl::Kernel cfgStepKernel;

public:
    DiffusionSchedule schedule;
    std::vector<int> timesteps;
    int inference_steps;

    DDIMSampler(
        mlkl::Context& context,
        mlkl::ElementType et,
        DiffusionSchedule sched,
        int infer_steps)
        : ctx(context)
        , elementType(et)
        , schedule(std::move(sched))
        , inference_steps(infer_steps)
    {
        int train_steps = schedule.train_steps;

        // Match diffusers DDIM timestep schedule exactly:
        // step_ratio = train_steps // infer_steps
        // timesteps = [0, step_ratio, 2*step_ratio, ..., (infer_steps-1)*step_ratio] reversed
        timesteps.clear();
        int step_ratio = train_steps / infer_steps;
        for (int i = infer_steps - 1; i >= 0; i--)
        {
            timesteps.push_back(i * step_ratio);
        }

        // Standard DDIM step kernel: x_{t-1} = c1 * x_t + c2 * eps
        {
            auto x_t = ctx.exprBuffer(0);
            auto eps = ctx.exprBuffer(1);
            auto c1  = ctx.exprUniformConstant(0);
            auto c2  = ctx.exprUniformConstant(1);
            updateKernel = ctx.elementwise(x_t * c1 + eps * c2, 4).type(et).build();
        }

        // CFG-fused step kernel:
        // x_prev = c1 * x_t + c2 * (eps_uncond + cfg_scale * (eps_cond - eps_uncond))
        {
            auto x_t        = ctx.exprBuffer(0);
            auto eps_uncond  = ctx.exprBuffer(1);
            auto eps_cond    = ctx.exprBuffer(2);
            auto c1          = ctx.exprUniformConstant(0);
            auto c2          = ctx.exprUniformConstant(1);
            auto cfg_scale   = ctx.exprUniformConstant(2);

            auto cfg_combined = eps_uncond + cfg_scale * (eps_cond - eps_uncond);
            cfgStepKernel = ctx.elementwise(x_t * c1 + cfg_combined * c2, 4)
                                .type(et).build();
        }
    }

    // Takes the Loop Index 'i' (from 0 to inference_steps-1)
    // timesteps are stored in descending order: [950, 900, ..., 50, 0]
    int step(
        mlkl::Task& task,
        mlkl::TensorView out_x_prev,
        mlkl::TensorView in_x_t,
        mlkl::TensorView in_eps,
        int index)
    {
        // 1. Map Index -> Training Timestep
        int t = timesteps[index];
        int t_prev = (index < inference_steps - 1) ? timesteps[index + 1] : -1;

        // 2. Get Alphas
        float alpha_bar_t = schedule.alphas_cumprod[t];
        float alpha_bar_prev = (t_prev >= 0) ? schedule.alphas_cumprod[t_prev] : 1.0f;

        float sqrt_alpha_bar_t = std::sqrt(alpha_bar_t);

        // 3. Compute DDIM Coefficients (eta=0)
        float sqrt_alpha_bar_prev = std::sqrt(alpha_bar_prev);
        float sqrt_one_minus_alpha_bar_t = std::sqrt(1.0f - alpha_bar_t);
        float sqrt_one_minus_alpha_bar_prev = std::sqrt(1.0f - alpha_bar_prev);

        float val_c1 = sqrt_alpha_bar_prev / sqrt_alpha_bar_t;
        float val_c2 = sqrt_one_minus_alpha_bar_prev -
                       (sqrt_alpha_bar_prev * sqrt_one_minus_alpha_bar_t / sqrt_alpha_bar_t);

        // 4. Execute
        mlkl::TensorView inputs[] = { in_x_t, in_eps };
        float uniforms[] = { val_c1, val_c2 };
        updateKernel.queueExecute(task, out_x_prev, inputs, 2, uniforms, 2);

        return t;
    }

    // CFG-fused step: takes batched noise prediction [2, H, W, C] with [uncond, cond]
    int stepWithCFG(
        mlkl::Task& task,
        mlkl::TensorView out_x_prev,
        mlkl::TensorView in_x_t,
        mlkl::TensorView noise_pred_batched,
        float guidance_scale,
        int index)
    {
        int t = timesteps[index];
        int t_prev = (index < inference_steps - 1) ? timesteps[index + 1] : -1;

        float alpha_bar_t = schedule.alphas_cumprod[t];
        float alpha_bar_prev = (t_prev >= 0) ? schedule.alphas_cumprod[t_prev] : 1.0f;

        float sqrt_alpha_bar_t = std::sqrt(alpha_bar_t);
        float sqrt_alpha_bar_prev = std::sqrt(alpha_bar_prev);
        float sqrt_one_minus_alpha_bar_t = std::sqrt(1.0f - alpha_bar_t);
        float sqrt_one_minus_alpha_bar_prev = std::sqrt(1.0f - alpha_bar_prev);

        float val_c1 = sqrt_alpha_bar_prev / sqrt_alpha_bar_t;
        float val_c2 = sqrt_one_minus_alpha_bar_prev -
                       (sqrt_alpha_bar_prev * sqrt_one_minus_alpha_bar_t / sqrt_alpha_bar_t);

        // Slice batched noise prediction into uncond [0] and cond [1]
        mlkl::Shape singleShape = out_x_prev.shape;
        size_t elementCount = singleShape.getElementCount();

        mlkl::TensorView eps_uncond = noise_pred_batched;
        eps_uncond.shape = singleShape;

        mlkl::TensorView eps_cond = noise_pred_batched;
        eps_cond.bufferView.offset += elementCount * mlkl::getElementTypeSize(elementType);
        eps_cond.shape = singleShape;

        // Execute fused CFG + DDIM step
        mlkl::TensorView inputs[] = { in_x_t, eps_uncond, eps_cond };
        float uniforms[] = { val_c1, val_c2, guidance_scale };
        cfgStepKernel.queueExecute(task, out_x_prev, inputs, 3, uniforms, 3);

        return t;
    }
};
