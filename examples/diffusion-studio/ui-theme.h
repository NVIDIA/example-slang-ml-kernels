// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "imgui.h"

// Named color constants for inline use in the UI code.
namespace UiTheme
{

// Image preview area background (darker than panels).
inline const ImVec4 kImageAreaBg = ImVec4(0.08f, 0.08f, 0.08f, 1.0f);

// Generate button (vivid blue).
inline const ImVec4 kGenerateButton = ImVec4(0.10f, 0.46f, 0.82f, 1.0f);
inline const ImVec4 kGenerateButtonHovered = ImVec4(0.16f, 0.54f, 0.92f, 1.0f);
inline const ImVec4 kGenerateButtonActive = ImVec4(0.07f, 0.36f, 0.70f, 1.0f);

// Dimmed text for placeholder / status.
inline const ImVec4 kPlaceholderText = ImVec4(0.35f, 0.35f, 0.35f, 1.0f);
inline const ImVec4 kStatusText = ImVec4(0.60f, 0.60f, 0.60f, 1.0f);

} // namespace UiTheme

// Apply the global ImGui dark theme (colors, borders, rounding).
// dpiScale = currentDpi / 96.0f  (pass 1.0f if unknown).
void setupUiTheme(float dpiScale = 1.0f);
