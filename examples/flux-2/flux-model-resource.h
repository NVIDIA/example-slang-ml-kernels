// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/slang-io.h"
#include "example-base/mlkl-app-base.h"
#include "qwen-encoder.h"

using namespace Slang;

// Shared resource paths for Flux 2 model assets and test data.
namespace FluxResources
{
inline const ExampleResources& getResourceBase()
{
    static const ExampleResources resourceBase("examples/flux-2");
    return resourceBase;
}

inline String getTokenizerJsonPath()
{
    return getResourceBase().resolveResource(
        "models/qwen3/4b/tokenizer/tokenizer.json");
}

inline String getTokenizerConfigPath()
{
    return getResourceBase().resolveResource(
        "models/qwen3/4b/tokenizer/tokenizer_config.json");
}

inline String getTokenizerTestReferencePath()
{
    return getResourceBase().resolveResource("test_data/tokenizer/reference.json");
}

inline String getQwen3ConfigPath()
{
    return getResourceBase().resolveResource(
        "models/qwen3/4b/text_encoder/config.json");
}

inline String getQwen3WeightsDir()
{
    return getResourceBase().resolveResource(
        "models/qwen3/4b/text_encoder");
}

inline String getQwen3WeightsDir(WeightPrecision precision)
{
    String fp8Dir = getResourceBase().resolveResource(
        "models/qwen3/4b/text_encoder_fp8");
    String bf16Dir = getResourceBase().resolveResource(
        "models/qwen3/4b/text_encoder");

    switch (precision)
    {
    case WeightPrecision::FP8:
        if (File::exists(fp8Dir))
            return fp8Dir;
        return bf16Dir; // fallback
    case WeightPrecision::BF16:
        if (File::exists(bf16Dir))
            return bf16Dir;
        return fp8Dir; // fallback
    case WeightPrecision::Auto:
    default:
        if (File::exists(fp8Dir))
            return fp8Dir;
        return bf16Dir;
    }
}

inline String getQwen3TestMetaPath()
{
    return getResourceBase().resolveResource("test_data/qwen3/meta.json");
}

inline String getFlux2DenoiserConfigPath()
{
    return getResourceBase().resolveResource(
        "models/flux-2/black-forest-labs_FLUX.2-klein-4B/transformer/config.json");
}

inline String getFlux2DenoiserFp8WeightsPath()
{
    return getResourceBase().resolveResource(
        "models/flux-2/black-forest-labs_FLUX.2-klein-4B/flux-2-klein-4b-fp8.safetensors");
}

inline String getFlux2DenoiserBf16WeightsPath()
{
    return getResourceBase().resolveResource(
        "models/flux-2/black-forest-labs_FLUX.2-klein-4B/flux-2-klein-4b.safetensors");
}

inline String getFlux2DenoiserWeightsPath()
{
    return getFlux2DenoiserFp8WeightsPath();
}

inline String getFlux2DenoiserWeightsPath(WeightPrecision precision)
{
    String fp8Path = getFlux2DenoiserFp8WeightsPath();
    String bf16Path = getFlux2DenoiserBf16WeightsPath();

    switch (precision)
    {
    case WeightPrecision::FP8:
        if (File::exists(fp8Path))
            return fp8Path;
        return bf16Path; // fallback
    case WeightPrecision::BF16:
        if (File::exists(bf16Path))
            return bf16Path;
        return fp8Path; // fallback
    case WeightPrecision::Auto:
    default:
        if (File::exists(fp8Path))
            return fp8Path;
        return bf16Path;
    }
}

inline String getFlux2DenoiserTestMetaPath()
{
    return getResourceBase().resolveResource("test_data/flux2/denoiser/meta.json");
}

inline String getFlux2VaeWeightsPath()
{
    return getResourceBase().resolveResource(
        "models/flux-2/black-forest-labs_FLUX.2-klein-4B/vae/diffusion_pytorch_model.safetensors");
}

inline String getFlux2VaeConfigPath()
{
    return getResourceBase().resolveResource(
        "models/flux-2/black-forest-labs_FLUX.2-klein-4B/vae/config.json");
}

inline String getFlux2VaeTestMetaPath()
{
    return getResourceBase().resolveResource("test_data/flux2/vae/meta.json");
}

inline String getFlux2VaeEncoderTestMetaPath()
{
    return getResourceBase().resolveResource("test_data/flux2/vae_encoder/meta.json");
}
} // namespace FluxResources
