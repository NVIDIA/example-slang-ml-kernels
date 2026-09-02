// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

/// @file kernel-com-bridge.h
/// @brief Helpers for implementing IKernel overrides in concrete kernel classes.
///
/// This header bridges the COM IKernel interface with internal kernel APIs.
/// It provides utilities for building EvalContext from flat input arrays,
/// extracting internal types from COM wrappers, and counting input slots.

#pragma once

#include "elementwise.h"
#include "inference-context.h"
#include "weight-file-impl.h"

#include <mlkl/mlkl-com.h>

namespace mlkl
{

// ============================================================================
// EvalContext helpers
// ============================================================================

/// Count the number of unique input slots required by a ProgramNode.
/// Returns max(sequenceNumber) + 1 across all buffer nodes.
inline uint32_t countProgramInputSlots(const ProgramNode& program)
{
    uint32_t maxSlot = 0;
    for (auto* bufNode : program.bufferNodes)
    {
        auto slot = (uint32_t)(bufNode->sequenceNumber + 1);
        if (slot > maxSlot)
            maxSlot = slot;
    }
    return maxSlot;
}

/// Count the number of unique uniform constant slots required by a ProgramNode.
/// Returns max(sequenceNumber) + 1 across all uniform constant nodes.
inline uint32_t countProgramUniformConstantSlots(const ProgramNode& program)
{
    uint32_t maxSlot = 0;
    for (auto* ucNode : program.uniformConstantNodes)
    {
        auto slot = ucNode->sequenceNumber + 1;
        if (slot > maxSlot)
            maxSlot = slot;
    }
    return maxSlot;
}

/// Merge the slot count from multiple programs via max().
inline uint32_t mergeSlotCount(uint32_t a, uint32_t b)
{
    return a > b ? a : b;
}

// ============================================================================
// Weight binding helpers
// ============================================================================

/// Find a tensor name by role in a WeightBinding array.
/// Returns nullptr if the role is not present.
inline const char* findBinding(
    const WeightBinding* bindings, uint32_t count, ParameterName role)
{
    for (uint32_t i = 0; i < count; i++)
    {
        if (bindings[i].role == role)
            return bindings[i].tensorName;
    }
    return nullptr;
}

/// Convert a ParameterName enum to a human-readable string (for error messages).
inline const char* getParameterNameString(ParameterName name)
{
    switch (name)
    {
    case ParameterName::Weight:      return "Weight";
    case ParameterName::Bias:        return "Bias";
    case ParameterName::Gamma:       return "Gamma";
    case ParameterName::Beta:        return "Beta";
    case ParameterName::WeightScale: return "WeightScale";
    case ParameterName::BiasScale:   return "BiasScale";
    case ParameterName::InputScale:  return "InputScale";
    case ParameterName::OutputScale: return "OutputScale";
    default:                         return "Unknown";
    }
}

/// Validate that all binding roles are in an allowed set.
/// Returns SLANG_OK if valid, or SLANG_E_INVALID_ARG if an unsupported role is found.
/// On failure, writes an error message to @p outError.
inline SlangResult validateBindingRoles(
    const WeightBinding* bindings,
    uint32_t bindingCount,
    const ParameterInfo* accepted,
    uint32_t acceptedCount,
    const char* kernelName,
    String& outError)
{
    for (uint32_t i = 0; i < bindingCount; i++)
    {
        bool found = false;
        for (uint32_t j = 0; j < acceptedCount; j++)
        {
            if (bindings[i].role == accepted[j].role)
            {
                found = true;
                break;
            }
        }
        if (!found)
        {
            StringBuilder sb;
            sb << kernelName << "::loadParams: unsupported parameter '"
               << getParameterNameString(bindings[i].role) << "'. Accepted:";
            for (uint32_t j = 0; j < acceptedCount; j++)
            {
                sb << (j > 0 ? ", " : " ") << getParameterNameString(accepted[j].role);
            }
            sb << ".";
            outError = sb.produceString();
            return SLANG_E_INVALID_ARG;
        }
    }
    return SLANG_OK;
}

/// Read a scalar float from a WeightInfo (e.g., quantization scale tensors).
/// Returns 0.0f if the data is invalid.
inline float readScalarFloat(const WeightInfo& info)
{
    if (info.dataSize >= sizeof(float) && info.data)
        return *static_cast<const float*>(info.data);
    return 0.0f;
}

// ============================================================================
// COM → internal type casts
// ============================================================================

/// Extract the SafeTensorsReader from an IWeightFile handle.
inline SafeTensorsReader* getReader(IWeightFile* file)
{
    return static_cast<WeightFileImpl*>(file)->getReader();
}

/// Cast ITask* to InferencingTask* (only valid for our implementation).
inline InferencingTask* asTask(ITask* task)
{
    return static_cast<InferencingTask*>(task);
}

} // namespace mlkl
