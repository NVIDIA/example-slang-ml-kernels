// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "imgui_slang_rhi.h"

#include "core/slang-io.h"
#include "core/slang-list.h"
#include "core/slang-string-util.h"
#include "core/slang-string.h"
#include "slang-rhi/shader-cursor.h"
#include "slang.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace Slang;

static void logDiagnostics(slang::IBlob* diagnostics)
{
    if (diagnostics && diagnostics->getBufferPointer())
    {
        printf("%s", (const char*)diagnostics->getBufferPointer());
    }
}

static Slang::Result loadRenderProgramFromSource(
    rhi::IDevice* device,
    const char* source,
    const char* vertexEntryPointName,
    const char* fragmentEntryPointName,
    rhi::IShaderProgram** outShaderProgram)
{
    auto slangSession = device->getSlangSession();
    slang::IModule* module = nullptr;
    ComPtr<slang::IBlob> diagnosticsBlob;
    Slang::String sourceString(source);
    auto hash = sourceString.getHashCode();
    Slang::StringBuilder moduleName;
    moduleName << "imgui_source_" << hash;
    auto srcBlob = Slang::StringUtil::createStringBlob(sourceString);
    module = slangSession->loadModuleFromSource(
        moduleName.getBuffer(),
        moduleName.getBuffer(),
        srcBlob,
        diagnosticsBlob.writeRef());
    logDiagnostics(diagnosticsBlob);
    if (!module)
        return SLANG_FAIL;

    Slang::List<ComPtr<slang::IComponentType>> componentTypes;
    componentTypes.add(ComPtr<slang::IComponentType>(module));

    ComPtr<slang::IEntryPoint> vertexEntryPoint;
    SLANG_RETURN_ON_FAIL(
        module->findEntryPointByName(vertexEntryPointName, vertexEntryPoint.writeRef()));
    componentTypes.add(ComPtr<slang::IComponentType>(vertexEntryPoint.get()));

    ComPtr<slang::IEntryPoint> fragmentEntryPoint;
    SLANG_RETURN_ON_FAIL(
        module->findEntryPointByName(fragmentEntryPointName, fragmentEntryPoint.writeRef()));
    componentTypes.add(ComPtr<slang::IComponentType>(fragmentEntryPoint.get()));

    Slang::List<slang::IComponentType*> rawComponentTypes;
    for (auto& compType : componentTypes)
        rawComponentTypes.add(compType.get());

    ComPtr<slang::IComponentType> linkedProgram;
    SlangResult result = slangSession->createCompositeComponentType(
        rawComponentTypes.getBuffer(),
        rawComponentTypes.getCount(),
        linkedProgram.writeRef(),
        diagnosticsBlob.writeRef());
    logDiagnostics(diagnosticsBlob);
    SLANG_RETURN_ON_FAIL(result);

    rhi::ShaderProgramDesc shaderProgramDesc = {};
    shaderProgramDesc.slangGlobalScope = linkedProgram;
    result = device->createShaderProgram(
        shaderProgramDesc,
        outShaderProgram,
        diagnosticsBlob.writeRef());
    logDiagnostics(diagnosticsBlob);
    return result;
}

static const char* kImGuiShaderSource = R"(
struct VSInput
{
    float2 pos : POSITION;
    float2 uv : TEXCOORD0;
    float4 color : COLOR0;
};

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : COLOR0;
};

Texture2D fontTexture;
SamplerState fontSampler;
float2 scale;
float2 translate;

[shader("vertex")]
VSOutput vertexMain(VSInput input)
{
    VSOutput output;
    output.position = float4(input.pos * scale + translate, 0.0f, 1.0f);
    output.uv = input.uv;
    output.color = input.color;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    float4 texColor = fontTexture.Sample(fontSampler, input.uv);
    return input.color * texColor;
}
)";

void ImGuiSlangRenderer::initialize(rhi::IDevice* device, rhi::Format targetFormat)
{
    m_device = device;
    m_targetFormat = targetFormat;
    createDeviceObjects();
    createFontsTexture();
}

void ImGuiSlangRenderer::shutdown()
{
    m_pipeline.setNull();
    m_inputLayout.setNull();
    m_shaderProgram.setNull();
    m_vertexBuffer.setNull();
    m_indexBuffer.setNull();
    m_fontTextureView.setNull();
    m_fontTexture.setNull();
    m_fontSampler.setNull();
}

void ImGuiSlangRenderer::rebuildFontAtlas()
{
    if (m_fontTextureView)
        m_fontTextureView.setNull();
    if (m_fontTexture)
        m_fontTexture.setNull();
    createFontsTexture();
}

void ImGuiSlangRenderer::createDeviceObjects()
{
    ComPtr<rhi::IShaderProgram> program;
    if (SLANG_FAILED(loadRenderProgramFromSource(
            m_device,
            kImGuiShaderSource,
            "vertexMain",
            "fragmentMain",
            program.writeRef())))
    {
        return;
    }
    m_shaderProgram = program;

    rhi::InputElementDesc elements[3] = {};
    elements[0].semanticName = "POSITION";
    elements[0].semanticIndex = 0;
    elements[0].format = rhi::Format::RG32Float;
    elements[0].offset = (uint32_t)offsetof(ImDrawVert, pos);
    elements[0].bufferSlotIndex = 0;

    elements[1].semanticName = "TEXCOORD";
    elements[1].semanticIndex = 0;
    elements[1].format = rhi::Format::RG32Float;
    elements[1].offset = (uint32_t)offsetof(ImDrawVert, uv);
    elements[1].bufferSlotIndex = 0;

    elements[2].semanticName = "COLOR";
    elements[2].semanticIndex = 0;
    elements[2].format = rhi::Format::RGBA8Unorm;
    elements[2].offset = (uint32_t)offsetof(ImDrawVert, col);
    elements[2].bufferSlotIndex = 0;

    rhi::VertexStreamDesc streamDesc = {};
    streamDesc.stride = sizeof(ImDrawVert);
    streamDesc.slotClass = rhi::InputSlotClass::PerVertex;
    streamDesc.instanceDataStepRate = 0;

    rhi::InputLayoutDesc inputLayoutDesc = {};
    inputLayoutDesc.inputElements = elements;
    inputLayoutDesc.inputElementCount = SLANG_COUNT_OF(elements);
    inputLayoutDesc.vertexStreams = &streamDesc;
    inputLayoutDesc.vertexStreamCount = 1;
    m_inputLayout = m_device->createInputLayout(inputLayoutDesc);

    rhi::ColorTargetDesc targetDesc = {};
    targetDesc.format = m_targetFormat;
    targetDesc.enableBlend = true;
    targetDesc.color.srcFactor = rhi::BlendFactor::SrcAlpha;
    targetDesc.color.dstFactor = rhi::BlendFactor::InvSrcAlpha;
    targetDesc.color.op = rhi::BlendOp::Add;
    targetDesc.alpha.srcFactor = rhi::BlendFactor::One;
    targetDesc.alpha.dstFactor = rhi::BlendFactor::InvSrcAlpha;
    targetDesc.alpha.op = rhi::BlendOp::Add;

    rhi::RenderPipelineDesc pipelineDesc = {};
    pipelineDesc.program = m_shaderProgram;
    pipelineDesc.inputLayout = m_inputLayout;
    pipelineDesc.primitiveTopology = rhi::PrimitiveTopology::TriangleList;
    pipelineDesc.targets = &targetDesc;
    pipelineDesc.targetCount = 1;
    pipelineDesc.depthStencil.depthTestEnable = false;
    pipelineDesc.depthStencil.depthWriteEnable = false;
    pipelineDesc.rasterizer.cullMode = rhi::CullMode::None;
    m_pipeline = m_device->createRenderPipeline(pipelineDesc);

    rhi::SamplerDesc samplerDesc = {};
    samplerDesc.minFilter = rhi::TextureFilteringMode::Linear;
    samplerDesc.magFilter = rhi::TextureFilteringMode::Linear;
    samplerDesc.mipFilter = rhi::TextureFilteringMode::Linear;
    samplerDesc.addressU = rhi::TextureAddressingMode::ClampToEdge;
    samplerDesc.addressV = rhi::TextureAddressingMode::ClampToEdge;
    samplerDesc.addressW = rhi::TextureAddressingMode::ClampToEdge;
    m_fontSampler = m_device->createSampler(samplerDesc);
}

void ImGuiSlangRenderer::createFontsTexture()
{
    ImGuiIO& io = ImGui::GetIO();
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    rhi::TextureDesc desc = {};
    desc.type = rhi::TextureType::Texture2D;
    desc.size.width = width;
    desc.size.height = height;
    desc.size.depth = 1;
    desc.mipCount = 1;
    desc.format = rhi::Format::RGBA8Unorm;
    desc.usage = rhi::TextureUsage::ShaderResource;

    rhi::SubresourceData initData = {};
    initData.data = pixels;
    initData.rowPitch = width * 4;
    initData.slicePitch = initData.rowPitch * height;

    m_fontTexture = m_device->createTexture(desc, &initData);
    m_fontTextureView = m_device->createTextureView(m_fontTexture, {});
    io.Fonts->SetTexID((ImTextureID)m_fontTextureView.get());
}

void ImGuiSlangRenderer::ensureBuffers(int vertexCount, int indexCount)
{
    size_t requiredVertexSize = vertexCount * sizeof(ImDrawVert);
    if (!m_vertexBuffer || m_vertexBufferSize < requiredVertexSize)
    {
        m_vertexBufferSize = std::max(requiredVertexSize, m_vertexBufferSize * 2 + 4096);
        rhi::BufferDesc desc = {};
        desc.size = m_vertexBufferSize;
        desc.memoryType = rhi::MemoryType::Upload;
        desc.usage = rhi::BufferUsage::VertexBuffer;
        desc.defaultState = rhi::ResourceState::VertexBuffer;
        desc.label = "ImGuiVertexBuffer";
        m_vertexBuffer = m_device->createBuffer(desc);
    }

    size_t requiredIndexSize = indexCount * sizeof(ImDrawIdx);
    if (!m_indexBuffer || m_indexBufferSize < requiredIndexSize)
    {
        m_indexBufferSize = std::max(requiredIndexSize, m_indexBufferSize * 2 + 4096);
        rhi::BufferDesc desc = {};
        desc.size = m_indexBufferSize;
        desc.memoryType = rhi::MemoryType::Upload;
        desc.usage = rhi::BufferUsage::IndexBuffer;
        desc.defaultState = rhi::ResourceState::IndexBuffer;
        desc.label = "ImGuiIndexBuffer";
        m_indexBuffer = m_device->createBuffer(desc);
    }
}

void ImGuiSlangRenderer::render(
    ImDrawData* drawData,
    rhi::IRenderPassEncoder* passEncoder,
    int fbWidth,
    int fbHeight)
{
    if (!drawData || drawData->TotalVtxCount == 0)
        return;

    ensureBuffers(drawData->TotalVtxCount, drawData->TotalIdxCount);

    void* vertexData = nullptr;
    void* indexData = nullptr;
    m_device->mapBuffer(m_vertexBuffer, rhi::CpuAccessMode::Write, &vertexData);
    m_device->mapBuffer(m_indexBuffer, rhi::CpuAccessMode::Write, &indexData);

    ImDrawVert* vtxDst = (ImDrawVert*)vertexData;
    ImDrawIdx* idxDst = (ImDrawIdx*)indexData;
    for (int n = 0; n < drawData->CmdListsCount; n++)
    {
        const ImDrawList* cmdList = drawData->CmdLists[n];
        memcpy(vtxDst, cmdList->VtxBuffer.Data, cmdList->VtxBuffer.Size * sizeof(ImDrawVert));
        memcpy(idxDst, cmdList->IdxBuffer.Data, cmdList->IdxBuffer.Size * sizeof(ImDrawIdx));
        vtxDst += cmdList->VtxBuffer.Size;
        idxDst += cmdList->IdxBuffer.Size;
    }

    m_device->unmapBuffer(m_vertexBuffer);
    m_device->unmapBuffer(m_indexBuffer);

    auto rootObject = passEncoder->bindPipeline(m_pipeline);
    rhi::ShaderCursor rootCursor(rootObject);
    rootCursor["fontSampler"].setBinding(m_fontSampler);

    const ImVec2 displayPos = drawData->DisplayPos;
    const ImVec2 displaySize = drawData->DisplaySize;
    const ImVec2 fbScale = drawData->FramebufferScale;

    if (displaySize.x <= 0.0f || displaySize.y <= 0.0f)
        return;

    float scale[2] = {
        2.0f / displaySize.x,
        -2.0f / displaySize.y,
    };
    float translate[2] = {
        -1.0f - displayPos.x * scale[0],
        1.0f - displayPos.y * scale[1],
    };
    rootCursor["scale"].setData(scale, sizeof(scale));
    rootCursor["translate"].setData(translate, sizeof(translate));

    rhi::RenderState state = {};
    state.viewports[0] = rhi::Viewport::fromSize((float)fbWidth, (float)fbHeight);
    state.viewportCount = 1;
    state.vertexBuffers[0] = m_vertexBuffer;
    state.vertexBufferCount = 1;
    state.indexBuffer = m_indexBuffer;
    state.indexFormat =
        sizeof(ImDrawIdx) == 2 ? rhi::IndexFormat::Uint16 : rhi::IndexFormat::Uint32;

    int globalVtxOffset = 0;
    int globalIdxOffset = 0;
    rhi::ITextureView* lastTexture = nullptr;

    for (int n = 0; n < drawData->CmdListsCount; n++)
    {
        const ImDrawList* cmdList = drawData->CmdLists[n];
        for (int cmdIndex = 0; cmdIndex < cmdList->CmdBuffer.Size; cmdIndex++)
        {
            const ImDrawCmd* cmd = &cmdList->CmdBuffer[cmdIndex];
            if (cmd->UserCallback)
            {
                cmd->UserCallback(cmdList, cmd);
                continue;
            }

            float clipMinX = (cmd->ClipRect.x - displayPos.x) * fbScale.x;
            float clipMinY = (cmd->ClipRect.y - displayPos.y) * fbScale.y;
            float clipMaxX = (cmd->ClipRect.z - displayPos.x) * fbScale.x;
            float clipMaxY = (cmd->ClipRect.w - displayPos.y) * fbScale.y;

            if (clipMaxX <= clipMinX || clipMaxY <= clipMinY)
                continue;

            uint32_t scissorMinX = (uint32_t)std::max(0.0f, clipMinX);
            uint32_t scissorMinY = (uint32_t)std::max(0.0f, clipMinY);
            uint32_t scissorMaxX = (uint32_t)std::min((float)fbWidth, clipMaxX);
            uint32_t scissorMaxY = (uint32_t)std::min((float)fbHeight, clipMaxY);

            state.scissorRects[0].minX = scissorMinX;
            state.scissorRects[0].minY = scissorMinY;
            state.scissorRects[0].maxX = scissorMaxX;
            state.scissorRects[0].maxY = scissorMaxY;
            state.scissorRectCount = 1;
            passEncoder->setRenderState(state);

            ImTextureID texId = cmd->GetTexID();
            rhi::ITextureView* textureView =
                texId ? (rhi::ITextureView*)texId : m_fontTextureView.get();
            if (textureView != lastTexture)
            {
                rootCursor["fontTexture"].setBinding(textureView);
                lastTexture = textureView;
            }

            rhi::DrawArguments args = {};
            args.vertexCount = cmd->ElemCount;
            args.startIndexLocation = globalIdxOffset + (int)cmd->IdxOffset;
            args.startVertexLocation = globalVtxOffset + (int)cmd->VtxOffset;
            passEncoder->drawIndexed(args);
        }
        globalIdxOffset += cmdList->IdxBuffer.Size;
        globalVtxOffset += cmdList->VtxBuffer.Size;
    }
}
