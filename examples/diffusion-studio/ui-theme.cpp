// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "ui-theme.h"

void setupUiTheme(float dpiScale)
{
    ImGuiStyle& style = ImGui::GetStyle();

    // Remove all borders — use padding/contrast to separate regions
    style.WindowBorderSize = 0.0f;
    style.ChildBorderSize = 0.0f;
    style.FrameBorderSize = 0.0f;
    style.PopupBorderSize = 0.0f;
    style.TabBorderSize = 0.0f;

    // DPI-scaled rounding
    style.FrameRounding = 4.0f * dpiScale;
    style.GrabRounding = 4.0f * dpiScale;
    style.PopupRounding = 4.0f * dpiScale;

    ImVec4* c = style.Colors;

    // Backgrounds
    c[ImGuiCol_WindowBg] = ImVec4(0.16f, 0.16f, 0.16f, 1.0f); // panel background
    c[ImGuiCol_ChildBg] = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);     // transparent by default
    c[ImGuiCol_PopupBg] = ImVec4(0.12f, 0.12f, 0.12f, 1.0f);

    // Text
    c[ImGuiCol_Text] = ImVec4(0.85f, 0.85f, 0.85f, 1.0f);
    c[ImGuiCol_TextDisabled] = ImVec4(0.45f, 0.45f, 0.45f, 1.0f);

    // Frames (input fields, combo boxes) — slightly lighter than panel
    c[ImGuiCol_FrameBg] = ImVec4(0.22f, 0.22f, 0.22f, 1.0f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.26f, 0.26f, 0.26f, 1.0f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.18f, 0.18f, 0.18f, 1.0f);

    // Buttons (default muted style for Save, etc.)
    c[ImGuiCol_Button] = ImVec4(0.24f, 0.24f, 0.25f, 1.0f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.30f, 0.30f, 0.31f, 1.0f);
    c[ImGuiCol_ButtonActive] = ImVec4(0.18f, 0.18f, 0.19f, 1.0f);

    // Headers (combo selected row, selectable)
    c[ImGuiCol_Header] = ImVec4(0.22f, 0.22f, 0.24f, 1.0f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.28f, 0.28f, 0.30f, 1.0f);
    c[ImGuiCol_HeaderActive] = ImVec4(0.18f, 0.18f, 0.20f, 1.0f);

    // Borders (invisible)
    c[ImGuiCol_Border] = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
    c[ImGuiCol_BorderShadow] = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);

    // Scrollbar
    c[ImGuiCol_ScrollbarBg] = ImVec4(0.10f, 0.10f, 0.10f, 0.5f);
    c[ImGuiCol_ScrollbarGrab] = ImVec4(0.28f, 0.28f, 0.30f, 1.0f);
    c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.34f, 0.34f, 0.36f, 1.0f);
    c[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.40f, 0.40f, 0.42f, 1.0f);

    // Slider / CheckMark — accent blue
    c[ImGuiCol_SliderGrab] = ImVec4(0.28f, 0.56f, 1.0f, 1.0f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.37f, 0.61f, 1.0f, 1.0f);
    c[ImGuiCol_CheckMark] = ImVec4(0.28f, 0.56f, 1.0f, 1.0f);

    // Text selection
    c[ImGuiCol_TextSelectedBg] = ImVec4(0.28f, 0.56f, 1.0f, 0.35f);

    // Separator
    c[ImGuiCol_Separator] = ImVec4(0.20f, 0.20f, 0.20f, 1.0f);
    c[ImGuiCol_SeparatorHovered] = ImVec4(0.20f, 0.20f, 0.20f, 1.0f);
    c[ImGuiCol_SeparatorActive] = ImVec4(0.20f, 0.20f, 0.20f, 1.0f);

    // Resize grip
    c[ImGuiCol_ResizeGrip] = ImVec4(0.24f, 0.24f, 0.25f, 0.5f);
    c[ImGuiCol_ResizeGripHovered] = ImVec4(0.28f, 0.56f, 1.0f, 0.67f);
    c[ImGuiCol_ResizeGripActive] = ImVec4(0.28f, 0.56f, 1.0f, 0.95f);
}
