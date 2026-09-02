// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "imgui.h"
#include "slang-com-ptr.h"
#include "slang-rhi.h"

class ImGuiSlangRenderer
{
public:
    void initialize(rhi::IDevice* device, rhi::Format targetFormat);
    void shutdown();
    void render(
        ImDrawData* drawData,
        rhi::IRenderPassEncoder* passEncoder,
        int fbWidth,
        int fbHeight);
    void rebuildFontAtlas();

private:
    void createDeviceObjects();
    void createFontsTexture();
    void ensureBuffers(int vertexCount, int indexCount);

    Slang::ComPtr<rhi::IDevice> m_device;
    rhi::Format m_targetFormat = rhi::Format::Undefined;

    Slang::ComPtr<rhi::IShaderProgram> m_shaderProgram;
    Slang::ComPtr<rhi::IInputLayout> m_inputLayout;
    Slang::ComPtr<rhi::IRenderPipeline> m_pipeline;

    Slang::ComPtr<rhi::IBuffer> m_vertexBuffer;
    Slang::ComPtr<rhi::IBuffer> m_indexBuffer;
    size_t m_vertexBufferSize = 0;
    size_t m_indexBufferSize = 0;

    Slang::ComPtr<rhi::ITexture> m_fontTexture;
    Slang::ComPtr<rhi::ITextureView> m_fontTextureView;
    Slang::ComPtr<rhi::ISampler> m_fontSampler;
};
