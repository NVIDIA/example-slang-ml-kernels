// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "slang-basic.h"
#include "slang-json-value.h"
#include "slang-source-loc.h"

namespace mlkl
{

struct ParsedJsonContent : public Slang::RefObject
{
    Slang::RefPtr<Slang::JSONContainer> container;
    Slang::JSONValue rootValue;
    Slang::SourceManager sourceManager;
};

Slang::RefPtr<ParsedJsonContent> parseJson(Slang::UnownedStringSlice jsonText);

} // namespace mlkl
