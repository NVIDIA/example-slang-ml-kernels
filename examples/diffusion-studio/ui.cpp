// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "ui.h"

#include "core/slang-platform.h"
#include "imgui.h"
#include "imgui_stdlib.h"
#include "sample-prompts.h"
#include "ui-theme.h"

#include <cfloat>
#include <cstdio>

// ============================================================================
// Left panel: controls
// ============================================================================

void drawControlPanel(UiState& ui, float uiScale, float panelWidth, float statusBarHeight)
{
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f * uiScale, 12.0f * uiScale));
    ImGui::BeginChild("LeftPanel", ImVec2(panelWidth, -statusBarHeight), false);

    float contentWidth = ImGui::GetContentRegionAvail().x;
    float labelWidth = 100.0f * uiScale;
    float inputWidth = contentWidth - labelWidth - ImGui::GetStyle().ItemSpacing.x;
    auto& models = *ui.models;

    // --- Model ---
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Model");
    ImGui::SameLine(labelWidth);
    ImGui::PushItemWidth(inputWidth);
    if (ImGui::BeginCombo(
            "##model",
            ui.selectedModelIndex >= 0 ? models[ui.selectedModelIndex].info.displayName : "(none)"))
    {
        for (int i = 0; i < (int)models.size(); i++)
        {
            if (!models[i].available)
                continue;
            bool selected = (i == ui.selectedModelIndex);
            if (ImGui::Selectable(models[i].info.displayName, selected))
            {
                ui.selectedModelIndex = i;
                ui.selectedResolutionIndex = models[i].info.defaultResolutionIndex;
                ui.selectedPrecisionIndex = models[i].info.defaultPrecisionIndex;
                ui.steps = models[i].info.defaultSteps;
                ui.guidanceScale = models[i].info.defaultGuidanceScale;
            }
            if (selected)
                ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    ImGui::PopItemWidth();

    // --- Precision ---
    if (ui.selectedModelIndex >= 0 && models[ui.selectedModelIndex].info.numPrecisionOptions > 1)
    {
        auto& entry = models[ui.selectedModelIndex];
        auto precisionLabel = [](ModelPrecision p) -> const char*
        {
            switch (p)
            {
            case ModelPrecision_FP8:
                return "FP8";
            case ModelPrecision_BF16:
                return "BF16";
            case ModelPrecision_Fp16:
                return "FP16";
            case ModelPrecision_Fp32:
                return "FP32";
            case ModelPrecision_Auto:
            default:
                return "Auto";
            }
        };
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Precision");
        ImGui::SameLine(labelWidth);
        ImGui::PushItemWidth(inputWidth);
        if (ImGui::BeginCombo(
                "##precision",
                precisionLabel(entry.info.precisionOptions[ui.selectedPrecisionIndex])))
        {
            for (int p = 0; p < entry.info.numPrecisionOptions && p < 4; p++)
            {
                bool selected = (p == ui.selectedPrecisionIndex);
                if (ImGui::Selectable(precisionLabel(entry.info.precisionOptions[p]), selected))
                    ui.selectedPrecisionIndex = p;
                if (selected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        ImGui::PopItemWidth();
    }

    // --- Resolution ---
    if (ui.selectedModelIndex >= 0 && models[ui.selectedModelIndex].info.numResolutionOptions > 1)
    {
        auto& entry = models[ui.selectedModelIndex];
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Resolution");
        ImGui::SameLine(labelWidth);
        ImGui::PushItemWidth(inputWidth);
        char resLabel[32];
        snprintf(
            resLabel,
            sizeof(resLabel),
            "%dx%d",
            entry.info.resolutionOptions[ui.selectedResolutionIndex],
            entry.info.resolutionOptions[ui.selectedResolutionIndex]);
        if (ImGui::BeginCombo("##resolution", resLabel))
        {
            for (int r = 0; entry.info.resolutionOptions[r] != 0 && r < 4; r++)
            {
                char label[32];
                snprintf(
                    label,
                    sizeof(label),
                    "%dx%d",
                    entry.info.resolutionOptions[r],
                    entry.info.resolutionOptions[r]);
                bool selected = (r == ui.selectedResolutionIndex);
                if (ImGui::Selectable(label, selected))
                    ui.selectedResolutionIndex = r;
                if (selected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        ImGui::PopItemWidth();
    }

    // --- Steps ---
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Steps");
    ImGui::SameLine(labelWidth);
    ImGui::PushItemWidth(inputWidth);
    ImGui::InputInt("##steps", &ui.steps, 1, 5);
    if (ui.steps < 1)
        ui.steps = 1;
    if (ui.steps > 50)
        ui.steps = 50;
    ImGui::PopItemWidth();

    // --- CFG ---
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("CFG");
    ImGui::SameLine(labelWidth);
    ImGui::PushItemWidth(inputWidth);
    ImGui::InputFloat("##cfg", &ui.guidanceScale, 0.1f, 1.0f, "%.1f");
    if (ui.guidanceScale < 1.0f)
        ui.guidanceScale = 1.0f;
    if (ui.guidanceScale > 20.0f)
        ui.guidanceScale = 20.0f;
    ImGui::PopItemWidth();

    // --- Seed ---
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Seed");
    ImGui::SameLine(labelWidth);
    ImGui::PushItemWidth(inputWidth);
    ImGui::InputInt("##seed", &ui.seed);
    ImGui::PopItemWidth();

    // --- Image Prompt (only when model supports it) ---
    if (ui.modelSupportsImagePrompt)
    {
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(2.0f * uiScale, 2.0f * uiScale));
        ImGui::Checkbox("Image Prompt", &ui.imagePromptEnabled);
        ImGui::PopStyleVar();

        if (ui.imagePromptEnabled)
        {
            // Image preview area
            float previewHeight = contentWidth * 0.6f;
            ImVec2 boxPos = ImGui::GetCursorScreenPos();
            ImVec2 boxSize(contentWidth, previewHeight);

            // Detect hover and click on the box area
            ImGui::InvisibleButton("##refImageArea", boxSize);
            bool hovered = ImGui::IsItemHovered();
            bool clicked = ImGui::IsItemClicked(ImGuiMouseButton_Left);

            // Draw border (highlighted on hover)
            ImDrawList* drawList = ImGui::GetWindowDrawList();
            float borderWidth = 2.0f * uiScale;
            ImU32 borderColor = hovered ? IM_COL32(180, 200, 255, 255)  // accent blue
                                        : IM_COL32(100, 100, 100, 255); // gray
            drawList->AddRect(
                boxPos,
                ImVec2(boxPos.x + boxSize.x, boxPos.y + boxSize.y),
                borderColor,
                0.0f,
                0,
                borderWidth);

            if (ui.refImageTextureView)
            {
                // Draw the image scaled to fit inside the box, centered
                float imgAspect = (float)ui.refImageWidth / (float)ui.refImageHeight;
                float boxAspect = boxSize.x / boxSize.y;
                float dispW, dispH;
                if (imgAspect > boxAspect)
                {
                    dispW = boxSize.x - 2 * borderWidth;
                    dispH = dispW / imgAspect;
                }
                else
                {
                    dispH = boxSize.y - 2 * borderWidth;
                    dispW = dispH * imgAspect;
                }
                float padX = (boxSize.x - dispW) * 0.5f;
                float padY = (boxSize.y - dispH) * 0.5f;
                drawList->AddImage(
                    (ImTextureID)ui.refImageTextureView,
                    ImVec2(boxPos.x + padX, boxPos.y + padY),
                    ImVec2(boxPos.x + padX + dispW, boxPos.y + padY + dispH));
            }
            else
            {
                // Placeholder text centered in box
                const char* placeholder = "Click to load image";
                ImVec2 textSize = ImGui::CalcTextSize(placeholder);
                float textX = boxPos.x + (boxSize.x - textSize.x) * 0.5f;
                float textY = boxPos.y + (boxSize.y - textSize.y) * 0.5f;
                drawList->AddText(
                    ImVec2(textX, textY),
                    IM_COL32(100, 100, 100, 255),
                    placeholder);
            }

            // Open context menu on click
            if (clicked)
                ImGui::OpenPopup("RefImageMenu");

            if (ImGui::BeginPopup("RefImageMenu"))
            {
                if (ImGui::MenuItem("Load from File..."))
                    ui.wantLoadRefImage = true;
#if SLANG_WINDOWS_FAMILY
                if (ImGui::MenuItem("Paste from Clipboard"))
                    ui.wantPasteRefImage = true;
#endif
                if (ImGui::MenuItem("Copy from Output", nullptr, false, ui.hasImageData))
                    ui.wantCopyOutputToRef = true;
                ImGui::Separator();
                if (ImGui::MenuItem("Clear", nullptr, false, ui.refImageTextureView != nullptr))
                    ui.wantClearRefImage = true;
                ImGui::EndPopup();
            }
        }
    }

    // --- Prompt (fills remaining height minus buttons row) ---
    ImGui::TextUnformatted("Prompt");
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(4.0f * uiScale, 2.0f * uiScale));
    float sampleBtnWidth = ImGui::CalcTextSize("Sample").x + 2.0f * 4.0f * uiScale;
    ImGui::SameLine(contentWidth - sampleBtnWidth);
    if (ImGui::SmallButton("Sample"))
    {
        ui.samplePromptIndex = (ui.samplePromptIndex + 1) % kSamplePromptCount;
        *ui.prompt = kSamplePrompts[ui.samplePromptIndex];
    }
    ImGui::PopStyleVar();
    float buttonRowHeight = ImGui::GetFrameHeightWithSpacing();
    float promptHeight = ImGui::GetContentRegionAvail().y - buttonRowHeight;
    if (promptHeight < 60.0f * uiScale)
        promptHeight = 60.0f * uiScale;
    ImGui::InputTextMultiline(
        "##prompt",
        ui.prompt,
        ImVec2(-FLT_MIN, promptHeight),
        ImGuiInputTextFlags_WordWrap);

    // --- Generate / Save buttons ---
    float buttonWidth = (contentWidth - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
    bool canGenerate = ui.selectedModelIndex >= 0 && models[ui.selectedModelIndex].available;
    if (!canGenerate)
        ImGui::BeginDisabled();
    ImGui::PushStyleColor(ImGuiCol_Button, UiTheme::kGenerateButton);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, UiTheme::kGenerateButtonHovered);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, UiTheme::kGenerateButtonActive);
    if (ImGui::Button("Generate", ImVec2(buttonWidth, 0)))
        ui.wantGenerate = true;
    ImGui::PopStyleColor(3);
    if (!canGenerate)
        ImGui::EndDisabled();

    ImGui::SameLine();
    if (!ui.hasImageData)
        ImGui::BeginDisabled();
    if (ImGui::Button("Save", ImVec2(buttonWidth, 0)))
        ui.wantSave = true;
    if (!ui.hasImageData)
        ImGui::EndDisabled();

    ImGui::EndChild();
    ImGui::PopStyleVar(); // WindowPadding
}

// ============================================================================
// Right panel: image preview + progress overlay
// ============================================================================

void drawImagePreview(UiState& ui, const FrameState& frame, float uiScale, float statusBarHeight)
{
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, UiTheme::kImageAreaBg);
    ImGui::BeginChild("ImagePreview", ImVec2(0, -statusBarHeight), false);

    if (ui.outputTextureView)
    {
        ImVec2 avail = ImGui::GetContentRegionAvail();
        ImVec2 imageSize((float)ui.outputWidth, (float)ui.outputHeight);
        float scale = 1.0f;
        if (imageSize.x > 0.0f && imageSize.y > 0.0f)
        {
            float sx = avail.x / imageSize.x;
            float sy = avail.y / imageSize.y;
            scale = sx < sy ? sx : sy;
            if (scale <= 0.0f)
                scale = 1.0f;
        }
        ImVec2 displaySize(imageSize.x * scale, imageSize.y * scale);
        float padX = (avail.x - displaySize.x) * 0.5f;
        float padY = (avail.y - displaySize.y) * 0.5f;
        if (padX > 0.0f)
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + padX);
        if (padY > 0.0f)
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + padY);
        ImGui::Image((ImTextureID)ui.outputTextureView, displaySize);

        // Right-click context menu on the result image
        if (ImGui::IsItemClicked(ImGuiMouseButton_Right))
            ImGui::OpenPopup("OutputImageMenu");
    }
    else
    {
        ImGui::PushStyleColor(ImGuiCol_Text, UiTheme::kPlaceholderText);
        ImGui::TextUnformatted("No image generated.");
        ImGui::PopStyleColor();
    }

    if (ImGui::BeginPopup("OutputImageMenu"))
    {
        if (ImGui::MenuItem("Copy", "Ctrl+C"))
            ui.wantCopyToClipboard = true;
        if (ImGui::MenuItem("Send to Prompt", nullptr, false, ui.modelSupportsImagePrompt))
        {
            ui.imagePromptEnabled = true;
            ui.wantCopyOutputToRef = true;
        }
        ImGui::EndPopup();
    }

    // --- Terminal-style progress overlay (only while worker is busy) ---
    if (frame.isWorking && !frame.progressLines.empty())
    {
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        ImVec2 winPos = ImGui::GetWindowPos();
        ImVec2 winSize = ImGui::GetWindowSize();

        float lineHeight = ImGui::GetTextLineHeightWithSpacing();
        float padding = 8.0f * uiScale;
        int lineCount = (int)frame.progressLines.size();

        float progressBarHeight = (frame.progressMax > 0) ? (6.0f * uiScale) : 0.0f;
        float overlayHeight = lineCount * lineHeight + 2.0f * padding + progressBarHeight;
        float overlayY = winPos.y + winSize.y - overlayHeight;

        // Semi-transparent black background
        drawList->AddRectFilled(
            ImVec2(winPos.x, overlayY),
            ImVec2(winPos.x + winSize.x, winPos.y + winSize.y),
            IM_COL32(0, 0, 0, 180));

        // Status text lines
        float textX = winPos.x + padding;
        float textY = overlayY + padding;
        for (int i = 0; i < lineCount; i++)
        {
            drawList->AddText(
                ImVec2(textX, textY + i * lineHeight),
                IM_COL32(220, 220, 230, 255),
                frame.progressLines[i].c_str());
        }

        // Progress bar at the very bottom of the overlay
        if (frame.progressMax > 0)
        {
            float barY = winPos.y + winSize.y - progressBarHeight;
            float fraction = (float)frame.progressCurrent / (float)frame.progressMax;
            if (fraction > 1.0f)
                fraction = 1.0f;
            float barWidth = winSize.x * fraction;
            drawList->AddRectFilled(
                ImVec2(winPos.x, barY),
                ImVec2(winPos.x + barWidth, barY + progressBarHeight),
                IM_COL32(66, 133, 244, 255));
        }
    }

    ImGui::EndChild();
    ImGui::PopStyleColor(); // ChildBg
}

// ============================================================================
// Status bar: spinner + text + cancel button
// ============================================================================

void drawStatusBar(UiState& ui, const FrameState& frame, float uiScale)
{
    ImGui::AlignTextToFramePadding();

    // Spinning indicator during generation
    if (frame.isWorking)
    {
        float radius = ImGui::GetTextLineHeight() * 0.4f;
        ImVec2 pos = ImGui::GetCursorScreenPos();
        float cx = pos.x + radius + 2.0f * uiScale;
        float cy = pos.y + ImGui::GetFrameHeight() * 0.5f;
        float t = (float)ImGui::GetTime();
        float aMin = t * 5.0f;
        float aMax = aMin + 3.14159f * 1.2f;
        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->PathArcTo(ImVec2(cx, cy), radius, aMin, aMax, 12);
        dl->PathStroke(IM_COL32(66, 133, 244, 255), 0, 2.0f * uiScale);
        ImGui::Dummy(ImVec2(radius * 2.0f + 4.0f * uiScale, 0));
        ImGui::SameLine();
    }

    ImGui::PushStyleColor(ImGuiCol_Text, UiTheme::kStatusText);
    ImGui::TextUnformatted(frame.statusText.c_str());
    ImGui::PopStyleColor();

    // Cancel button (red, right-aligned)
    if (frame.isWorking)
    {
        ImGui::SameLine(ImGui::GetWindowWidth() - 80.0f * uiScale);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.35f, 0.15f, 0.15f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.45f, 0.20f, 0.20f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.28f, 0.12f, 0.12f, 1.0f));
        if (ImGui::SmallButton("Cancel"))
            ui.wantCancel = true;
        ImGui::PopStyleColor(3);
    }
}
