// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "imgui.h"
#include "platform/window.h"

// Convert platform key code to ImGui key.
ImGuiKey toImGuiKey(platform::KeyCode key);

// Set up standard ImGui input callbacks on a window.
// Handles keyboard, mouse, and text input events.
void setupImGuiInputCallbacks(platform::Window* window);
