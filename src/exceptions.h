// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/slang-exception.h"

namespace mlkl
{

// Base class for all MLKL runtime errors.
// Extends Slang::Exception so it can be caught alongside Slang-defined exceptions.
class RuntimeErrorException : public Slang::Exception
{
public:
    RuntimeErrorException() {}
    RuntimeErrorException(const Slang::String& message)
        : Exception(message)
    {
    }
};

// Kernel configuration or input validation error.
// Thrown when a kernel receives arguments that violate its contract
// (e.g., unsupported tile sizes, missing capabilities, invalid parameters).
class KernelValidationException : public RuntimeErrorException
{
public:
    KernelValidationException() {}
    KernelValidationException(const Slang::String& message)
        : RuntimeErrorException(message)
    {
    }
};

// Shape or rank mismatch between tensors.
// Thrown when input/output shapes don't match expected dimensions,
// ranks are incompatible, or broadcast rules are violated.
class ShapeMismatchException : public KernelValidationException
{
public:
    ShapeMismatchException() {}
    ShapeMismatchException(const Slang::String& message)
        : KernelValidationException(message)
    {
    }
};

// Element type mismatch between tensors or parameters.
// Thrown when a tensor's element type doesn't match what a kernel expects,
// or when an unsupported element type is encountered.
class TypeMismatchException : public KernelValidationException
{
public:
    TypeMismatchException() {}
    TypeMismatchException(const Slang::String& message)
        : KernelValidationException(message)
    {
    }
};

// A required weight, input buffer, or resource is missing.
// Thrown when a kernel cannot find a weight tensor, input buffer,
// pipeline, or other prerequisite resource.
class WeightNotExistException : public RuntimeErrorException
{
public:
    WeightNotExistException() {}
    WeightNotExistException(const Slang::String& message)
        : RuntimeErrorException(message)
    {
    }
};

} // namespace mlkl
