// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "clipboard-image.h"
#include "core/slang-platform.h"
#include "example-base.h"
#include "example-base/image-utils.h"
#include "platform/window.h"
#include "half.h"
#include "imgui-util.h"
#include "imgui.h"
#include "imgui_slang_rhi.h"
#include "imgui_stdlib.h"
#include "sample-prompts.h"
#include "shared/diffusion_model_api.h"
#include "stb_image.h"
#include "tinyfiledialogs.h"
#include "ui-theme.h"
#include "ui.h"

#include <mlkl/mlkl.h>

#if SLANG_WINDOWS_FAMILY
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace Slang;
using namespace mlkl;
using Slang::Index;
using Slang::List;

// ============================================================================
// Job queue for worker thread
// ============================================================================

enum class JobType
{
    Inference,
    Exit
};

struct InferenceJob
{
    int modelIndex = -1;
    int resolution = 0;
    ModelPrecision precision = ModelPrecision_Auto;
    std::string prompt;
    uint32_t seed = 0;
    int steps = 4;
    float guidanceScale = 0.0f;

    // Reference image for image editing (empty = text-only)
    std::vector<float> refImageData; // Float32 RGB [0,1]
    int refImageWidth = 0;
    int refImageHeight = 0;
};

struct Job
{
    JobType type = JobType::Exit;
    InferenceJob inference;
};

class JobQueue
{
public:
    void push(const Job& job)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        // For inference jobs, replace any pending inference job (dedup)
        if (job.type == JobType::Inference)
        {
            for (auto& j : m_queue)
            {
                if (j.type == JobType::Inference)
                {
                    j = job;
                    m_cv.notify_one();
                    return;
                }
            }
        }
        m_queue.push_back(job);
        m_cv.notify_one();
    }

    Job pop() // blocking
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_cv.wait(lock, [this] { return !m_queue.empty(); });
        Job job = m_queue.front();
        m_queue.pop_front();
        return job;
    }

private:
    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::deque<Job> m_queue;
};

// ============================================================================
// Shared state between worker and UI threads
// ============================================================================

struct SharedState
{
    std::mutex mutex;

    // Written by worker, read by UI
    std::vector<uint8_t> pixelData; // RGBA8
    std::vector<float> floatData;   // Float32 RGB [-1,1] for saving
    int imageWidth = 0;
    int imageHeight = 0;
    bool imageReady = false;

    std::string statusText = "Ready";
    std::vector<std::string> progressLines;
    int progressCurrent = 0;
    int progressMax = 0;
    bool isWorking = false;
};

// ============================================================================
// Worker thread callbacks (called from worker thread, write to SharedState)
// ============================================================================

static void workerStatusCallback(const char* status, void* userData)
{
    auto* shared = static_cast<SharedState*>(userData);
    if (!status)
        return;
    printf("  %s\n", status);
    std::lock_guard<std::mutex> lock(shared->mutex);
    shared->statusText = status;
    shared->progressLines.push_back(status);
    static const int kMaxLines = 5;
    if ((int)shared->progressLines.size() > kMaxLines)
        shared->progressLines.erase(shared->progressLines.begin());
}

static void workerProgressCallback(int progress, int maxProgress, void* userData)
{
    auto* shared = static_cast<SharedState*>(userData);
    std::lock_guard<std::mutex> lock(shared->mutex);
    shared->progressCurrent = progress;
    shared->progressMax = maxProgress;
}

// ============================================================================
// Worker thread function
// ============================================================================

static void workerThreadFunc(
    JobQueue* queue,
    SharedState* shared,
    CancellationToken* cancelToken,
    const std::vector<ModelEntry>* models,
    rhi::DeviceType deviceType,
    bool useTensorCore,
    bool printProfileStats)
{
    // Create an MLKL context for the worker thread
    Slang::ComPtr<mlkl::IContext> workerCtx;
    try
    {
        mlkl::ContextDesc ctxDesc;
        ctxDesc.deviceType = deviceType;
        ctxDesc.useTensorCore = useTensorCore;
        SlangResult r = mlklCreateContext(&ctxDesc, workerCtx.writeRef());
        if (SLANG_FAILED(r) || !workerCtx)
            throw std::runtime_error("failed to create MLKL context");
        if (printProfileStats)
        {
            workerCtx->setCollectPerfMeasurements(true);
        }
    }
    catch (...)
    {
        std::lock_guard<std::mutex> lock(shared->mutex);
        shared->statusText = "Worker: failed to create GPU device";
        return;
    }
    auto workerDevice = workerCtx->getDevice();

    DiffusionModelHandle* modelHandle = nullptr;
    int loadedModelIndex = -1;
    int loadedResolution = 0;
    ModelPrecision loadedPrecision = ModelPrecision_Auto;

    while (true)
    {
        Job job = queue->pop();
        if (job.type == JobType::Exit)
            break;

        const auto& inf = job.inference;
        if (inf.modelIndex < 0 || inf.modelIndex >= (int)models->size())
            continue;
        const auto& entry = (*models)[inf.modelIndex];
        if (!entry.available)
            continue;

        {
            std::lock_guard<std::mutex> lock(shared->mutex);
            shared->isWorking = true;
            shared->progressLines.clear();
            shared->progressCurrent = 0;
            shared->progressMax = 0;
            shared->statusText = "Loading model...";
        }

        auto totalStart = std::chrono::high_resolution_clock::now();

        // Lazy load / switch model (resolution changes are handled via setOutputResolution).
        if (!modelHandle || loadedModelIndex != inf.modelIndex || loadedPrecision != inf.precision)
        {
            if (modelHandle)
            {
                (*models)[loadedModelIndex].api.destroyModel(modelHandle);
                modelHandle = nullptr;
            }

            DiffusionModelDesc desc = {};
            desc.context = workerCtx;
            desc.precision = inf.precision;
            desc.width = inf.resolution;
            desc.height = inf.resolution;
            desc.progressCallback = workerProgressCallback;
            desc.statusCallback = workerStatusCallback;
            desc.callbackUserData = shared;

            if (!entry.api.initModel(&desc, &modelHandle))
            {
                std::lock_guard<std::mutex> lock(shared->mutex);
                shared->statusText = "Failed to load model";
                shared->isWorking = false;
                continue;
            }
            loadedModelIndex = inf.modelIndex;
            loadedResolution = inf.resolution;
            loadedPrecision = inf.precision;
        }
        else if (loadedResolution != inf.resolution)
        {
            {
                std::lock_guard<std::mutex> lock(shared->mutex);
                shared->statusText = "Configuring resolution...";
            }
            if (!entry.api.setOutputResolution(modelHandle, inf.resolution, inf.resolution))
            {
                std::lock_guard<std::mutex> lock(shared->mutex);
                shared->statusText = "Failed to reconfigure resolution";
                shared->isWorking = false;
                continue;
            }
            loadedResolution = inf.resolution;
        }

        // Run inference
        cancelToken->reset();

        DiffusionRunParams params = {};
        // The prompt string is owned by the InferenceJob (std::string), which stays
        // alive for the duration of this scope.
        params.prompt = inf.prompt.c_str();
        params.seed = inf.seed;
        params.steps = inf.steps;
        params.guidanceScale = inf.guidanceScale;
        params.progressCallback = workerProgressCallback;
        params.statusCallback = workerStatusCallback;
        params.callbackUserData = shared;
        params.cancellationToken = cancelToken->asCToken();

        // Reference image (owned by InferenceJob, alive for this scope)
        params.referenceImageData = inf.refImageData.empty() ? nullptr : inf.refImageData.data();
        params.referenceImageWidth = inf.refImageWidth;
        params.referenceImageHeight = inf.refImageHeight;

        {
            std::lock_guard<std::mutex> lock(shared->mutex);
            shared->statusText = "Generating...";
        }

        Slang::ComPtr<rhi::IBuffer> outputBuffer;

        int result = entry.api.runInference(modelHandle, &params, outputBuffer.writeRef());

        if (result == DiffusionResult_Cancelled)
        {
            std::lock_guard<std::mutex> lock(shared->mutex);
            shared->statusText = "Cancelled";
            shared->isWorking = false;
            shared->progressCurrent = 0;
            shared->progressMax = 0;
            continue;
        }

        if (result != DiffusionResult_Success || !outputBuffer)
        {
            std::lock_guard<std::mutex> lock(shared->mutex);
            shared->statusText = "Inference failed";
            shared->isWorking = false;
            shared->progressCurrent = 0;
            shared->progressMax = 0;
            continue;
        }

        // Query output resolution
        int outW = 0, outH = 0;
        entry.api.getOutputResolution(modelHandle, &outW, &outH);
        if (outW <= 0 || outH <= 0)
        {
            std::lock_guard<std::mutex> lock(shared->mutex);
            shared->statusText = "Invalid output resolution";
            shared->isWorking = false;
            continue;
        }

        // CPU readback on worker device
        size_t elementCount = (size_t)outW * (size_t)outH * 3;
        std::vector<float> floatData(elementCount);
        workerDevice->readBuffer(outputBuffer, 0, elementCount * sizeof(float), floatData.data());

        // Convert [-1, 1] float to RGBA8
        size_t pixelCount = (size_t)outW * (size_t)outH;
        std::vector<uint8_t> rgba(pixelCount * 4);
        for (size_t i = 0; i < pixelCount; i++)
        {
            float r = floatData[i * 3 + 0];
            float g = floatData[i * 3 + 1];
            float b = floatData[i * 3 + 2];
            r = (r < -1.0f) ? -1.0f : (r > 1.0f ? 1.0f : r);
            g = (g < -1.0f) ? -1.0f : (g > 1.0f ? 1.0f : g);
            b = (b < -1.0f) ? -1.0f : (b > 1.0f ? 1.0f : b);
            r = (r + 1.0f) * 0.5f;
            g = (g + 1.0f) * 0.5f;
            b = (b + 1.0f) * 0.5f;
            rgba[i * 4 + 0] = (uint8_t)(r * 255.0f + 0.5f);
            rgba[i * 4 + 1] = (uint8_t)(g * 255.0f + 0.5f);
            rgba[i * 4 + 2] = (uint8_t)(b * 255.0f + 0.5f);
            rgba[i * 4 + 3] = 255;
        }

        auto totalEnd = std::chrono::high_resolution_clock::now();
        double totalMs = std::chrono::duration<double, std::milli>(totalEnd - totalStart).count();

        // Publish result to UI
        {
            std::lock_guard<std::mutex> lock(shared->mutex);
            shared->pixelData = std::move(rgba);
            shared->floatData = std::move(floatData);
            shared->imageWidth = outW;
            shared->imageHeight = outH;
            shared->imageReady = true;
            shared->isWorking = false;
            shared->progressCurrent = 0;
            shared->progressMax = 0;

            char buf[256];
            snprintf(
                buf,
                sizeof(buf),
                "%s | %dx%d | %.0f ms | %s: %s",
                entry.info.displayName,
                outW,
                outH,
                totalMs,
                rhi::getRHI()->getDeviceTypeName(workerDevice->getInfo().deviceType),
                workerDevice->getInfo().adapterName);
            shared->statusText = buf;
            if (printProfileStats)
            {
                entry.api.getContext(modelHandle)->printPerfMeasurements();
                entry.api.getContext(modelHandle)->printMemoryStats();
            }
        }
    }

    // Cleanup
    if (modelHandle && loadedModelIndex >= 0)
    {
        (*models)[loadedModelIndex].api.destroyModel(modelHandle);
    }
}

// ============================================================================
// Application
// ============================================================================

class DiffusionStudioApp : public WindowedAppBase
{
public:
    Slang::Result initialize()
    {
        // Enable debug layers BEFORE creating any device.  The worker thread's
        // InferencingContext also calls enableDebugLayers() but that happens
        // after the UI device is already created.  D3D12 requires debug layers
        // to be enabled before device creation; enabling them later can cause
        // "Removing Device" and swapchain failures.
#if defined(_DEBUG)
        rhi::getRHI()->enableDebugLayers();
#endif

        // Use the platform default device (D3D12 on Windows) for UI rendering.
        // The worker thread uses a separate Vulkan device for compute.
        // Using different driver stacks avoids driver-level contention that would
        // freeze the UI during heavy GPU compute dispatches.
        rhi::DeviceDesc deviceDesc;
        deviceDesc.deviceType = rhi::DeviceType::Default;
        auto device = rhi::getRHI()->createDevice(deviceDesc);
        // Create window at base logical size; will be resized for DPI below.
        SLANG_RETURN_ON_FAIL(initializeBase("Diffusion Studio", 1280, 960, device));

        // initializeBase already configured the surface. Query the actual format it chose
        // (which may differ from preferredFormat, e.g., linear vs SRGB) and use it
        // consistently for the ImGui renderer pipeline and all subsequent reconfigures.
        m_surfaceFormat = gSurface->getConfig()->format;
        configureSurface(1280, 960);
        m_surfaceReady = true;

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        auto& io = ImGui::GetIO();
        io.BackendFlags |= ImGuiBackendFlags_HasMouseCursors;
        io.BackendFlags |= ImGuiBackendFlags_HasSetMousePos;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
        io.SetClipboardTextFn = platform::setClipboardText;
        io.GetClipboardTextFn = platform::getClipboardText;

        setupImGuiInputCallbacks(gWindow);
        m_renderer.initialize(gDevice, m_surfaceFormat);

        // Set the native window handle on ImGui's main viewport so the built-in
        // Platform_SetImeDataFn can position the IME window at the text cursor.
        {
            auto nativeHandle = gWindow->getNativeHandle();
#if SLANG_WINDOWS_FAMILY
            if (nativeHandle.type == platform::WindowHandle::Type::Win32Handle)
                ImGui::GetMainViewport()->PlatformHandleRaw = (void*)nativeHandle.handleValues[0];
#endif
        }

        m_lastFrameTime = getCurrentTime();
        m_lastDpi = gWindow->getCurrentDpi();
        float initDpiScale = m_lastDpi > 0 ? (float)m_lastDpi / 96.0f : 1.0f;
        if (initDpiScale != 1.0f)
            gWindow->setClientSize((uint32_t)(1280 * initDpiScale), (uint32_t)(960 * initDpiScale));
        applyDpiScale(m_lastDpi);
        setupUiTheme(initDpiScale);

        // Pick a random starting index, then cycle sequentially on each "Sample" click
        std::srand((unsigned)std::time(nullptr));
        m_samplePromptIndex = std::rand() % kSamplePromptCount;
        m_prompt = kSamplePrompts[m_samplePromptIndex];

        // Discover available models by trying to load known DLLs
        discoverModels();

        // Spawn worker thread
        m_workerThread = std::thread(
            workerThreadFunc,
            &m_jobQueue,
            &m_shared,
            &m_cancelToken,
            &m_models,
            m_workerDeviceType,
            m_useTensorCore,
            m_printProfileStats);

        return SLANG_OK;
    }

    void windowSizeChanged() override
    {
        if (!m_surfaceReady)
            return;
        gQueue->waitOnHost();
        auto clientRect = gWindow->getClientRect();
        if (clientRect.width > 0 && clientRect.height > 0)
            configureSurface(clientRect.width, clientRect.height);
    }

    void finalize() override
    {
        // Signal worker to exit and wait
        Job exitJob;
        exitJob.type = JobType::Exit;
        m_jobQueue.push(exitJob);
        if (m_workerThread.joinable())
            m_workerThread.join();

        unloadAllModules();
        m_outputTextureView.setNull();
        m_outputTexture.setNull();
        m_renderer.shutdown();
        ImGui::DestroyContext();
        WindowedAppBase::finalize();

        // Explicitly release all RHI resources before leak dump runs.
        gSurface.setNull();
        gQueue.setNull();
        gDevice.setNull();
    }

protected:
    void renderFrame(rhi::ITexture* texture) override
    {
        auto clientRect = gWindow->getClientRect();
        const int fbWidth = clientRect.width;
        const int fbHeight = clientRect.height;

        auto& io = ImGui::GetIO();
        io.DisplaySize = ImVec2((float)fbWidth, (float)fbHeight);
        const int dpi = gWindow->getCurrentDpi();
        if (dpi != m_lastDpi && dpi > 0)
        {
            applyDpiScale(dpi);
            setupUiTheme((float)dpi / 96.0f);
        }
        io.DisplayFramebufferScale = ImVec2(1.0f, 1.0f);
        io.FontGlobalScale = 1.0f;

        int64_t now = getCurrentTime();
        double deltaSeconds = 0.0;
        if (m_lastFrameTime > 0)
        {
            deltaSeconds = double(now - m_lastFrameTime) / double(getTimerFrequency());
        }
        io.DeltaTime = deltaSeconds > 0.0 ? (float)deltaSeconds : (1.0f / 60.0f);
        m_lastFrameTime = now;

        // =====================================================================
        // Read shared state from worker (brief lock)
        // =====================================================================
        std::string frameStatusText;
        std::vector<std::string> frameProgressLines;
        int frameProgressCurrent = 0;
        int frameProgressMax = 0;
        bool frameIsWorking = false;
        {
            std::lock_guard<std::mutex> lock(m_shared.mutex);
            frameStatusText = m_shared.statusText;
            frameProgressLines = m_shared.progressLines;
            frameProgressCurrent = m_shared.progressCurrent;
            frameProgressMax = m_shared.progressMax;
            frameIsWorking = m_shared.isWorking;

            // If worker produced a new image, upload it to the UI device
            if (m_shared.imageReady)
            {
                m_outputWidth = m_shared.imageWidth;
                m_outputHeight = m_shared.imageHeight;

                // Save float data for Save button
                m_lastImageData.setCount((Index)m_shared.floatData.size());
                memcpy(
                    m_lastImageData.getBuffer(),
                    m_shared.floatData.data(),
                    m_shared.floatData.size() * sizeof(float));

                // Create GPU texture from RGBA8 pixels on UI device
                rhi::TextureDesc texDesc = {};
                texDesc.type = rhi::TextureType::Texture2D;
                texDesc.size.width = m_outputWidth;
                texDesc.size.height = m_outputHeight;
                texDesc.size.depth = 1;
                texDesc.mipCount = 1;
                texDesc.format = rhi::Format::RGBA8Unorm;
                texDesc.usage = rhi::TextureUsage::ShaderResource;

                rhi::SubresourceData subresource = {};
                subresource.data = m_shared.pixelData.data();
                subresource.rowPitch = m_outputWidth * 4;
                subresource.slicePitch = subresource.rowPitch * m_outputHeight;

                m_outputTexture = gDevice->createTexture(texDesc, &subresource);
                m_outputTextureView = gDevice->createTextureView(m_outputTexture, {});

                m_shared.imageReady = false;
            }
        }

        // =====================================================================
        // ImGui frame
        // =====================================================================
        float uiScale = m_lastDpi > 0 ? (float)m_lastDpi / 96.0f : 1.0f;
        ImGuiStyle& style = ImGui::GetStyle();
        style.WindowPadding = ImVec2(6.0f * uiScale, 6.0f * uiScale);
        style.FramePadding = ImVec2(8.0f * uiScale, 6.0f * uiScale);
        style.ItemSpacing = ImVec2(8.0f * uiScale, 8.0f * uiScale);
        ImGui::NewFrame();

        // Build per-frame state snapshot for UI functions
        FrameState frame;
        frame.statusText = frameStatusText;
        frame.progressLines = frameProgressLines;
        frame.progressCurrent = frameProgressCurrent;
        frame.progressMax = frameProgressMax;
        frame.isWorking = frameIsWorking;

        UiState ui;
        ui.models = &m_models;
        ui.selectedModelIndex = m_selectedModelIndex;
        ui.selectedResolutionIndex = m_selectedResolutionIndex;
        ui.selectedPrecisionIndex = m_selectedPrecisionIndex;
        ui.seed = m_seed;
        ui.steps = m_steps;
        ui.guidanceScale = m_guidanceScale;
        ui.prompt = &m_prompt;
        ui.samplePromptIndex = m_samplePromptIndex;
        ui.outputTextureView = m_outputTextureView.get();
        ui.outputWidth = m_outputWidth;
        ui.outputHeight = m_outputHeight;
        ui.hasImageData = m_lastImageData.getCount() > 0;

        // Image prompt state
        if (m_selectedModelIndex >= 0)
            ui.modelSupportsImagePrompt = m_models[m_selectedModelIndex].info.supportsImagePrompt;
        ui.imagePromptEnabled = m_imagePromptEnabled;
        ui.refImageTextureView = m_refImageTextureView.get();
        ui.refImageWidth = m_refImageWidth;
        ui.refImageHeight = m_refImageHeight;

        // Ctrl+Enter triggers generation
        if (!frameIsWorking && ImGui::IsKeyPressed(ImGuiKey_Enter, false) && io.KeyCtrl &&
            m_selectedModelIndex >= 0 && m_models[m_selectedModelIndex].available)
        {
            ui.wantGenerate = true;
        }

        // Ctrl+C: copy result image to clipboard when no text input is focused.
        if (ImGui::IsKeyPressed(ImGuiKey_C, false) && io.KeyCtrl && !ImGui::GetIO().WantTextInput &&
            ui.hasImageData)
        {
            ui.wantCopyToClipboard = true;
        }

        // Ctrl+V: if clipboard contains an image, always paste to image prompt
        // (even if a text box is focused). Otherwise let ImGui handle text paste.
        if (ImGui::IsKeyPressed(ImGuiKey_V, false) && io.KeyCtrl && ui.modelSupportsImagePrompt &&
            hasClipboardImage())
        {
            ui.imagePromptEnabled = true;
            ui.wantPasteRefImage = true;
            // Suppress ImGui's text paste by consuming the key event
            ImGui::GetIO().AddKeyEvent(ImGuiKey_V, false);
        }

        ImGuiWindowFlags windowFlags = ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize |
                                       ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoTitleBar |
                                       ImGuiWindowFlags_NoSavedSettings;
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2((float)fbWidth, (float)fbHeight));
        ImGui::Begin("Diffusion Studio", nullptr, windowFlags);

        float statusBarHeight = ImGui::GetFrameHeightWithSpacing();
        float leftPanelWidth = 320.0f * uiScale;

        drawControlPanel(ui, uiScale, leftPanelWidth, statusBarHeight);
        drawImagePreview(ui, frame, uiScale, statusBarHeight);
        drawStatusBar(ui, frame, uiScale);

        ImGui::End();
        ImGui::Render();

        // Update the system mouse cursor to match ImGui's requested cursor.
        updateMouseCursor();

        // Read back UI state changes
        m_selectedModelIndex = ui.selectedModelIndex;
        m_selectedResolutionIndex = ui.selectedResolutionIndex;
        m_selectedPrecisionIndex = ui.selectedPrecisionIndex;
        m_seed = ui.seed;
        m_steps = ui.steps;
        m_guidanceScale = ui.guidanceScale;
        m_samplePromptIndex = ui.samplePromptIndex;

        // Read back image prompt state
        m_imagePromptEnabled = ui.imagePromptEnabled;
        // Disable image prompt if model doesn't support it
        if (!ui.modelSupportsImagePrompt)
            m_imagePromptEnabled = false;

        // Handle UI actions.
        // Keep old ref image texture alive through render() -- ImGui's draw list may
        // still reference it. The ComPtrs are released at the end of this scope,
        // after render() has completed.
        auto prevRefTex = m_refImageTexture;
        auto prevRefTexView = m_refImageTextureView;

        if (ui.wantGenerate)
            submitGenerationJob();
        if (ui.wantSave)
            saveImage();
        if (ui.wantCancel)
            m_cancelToken.requestCancel();
        if (ui.wantLoadRefImage)
            loadRefImageFromFile();
        if (ui.wantPasteRefImage)
            pasteRefImageFromClipboard();
        if (ui.wantCopyOutputToRef)
            copyOutputToRefImage();
        if (ui.wantClearRefImage)
            clearRefImage();
        if (ui.wantCopyToClipboard)
            copyImageToClipboard();

        ComPtr<rhi::ITextureView> textureView = gDevice->createTextureView(texture, {});
        auto commandEncoder = gQueue->createCommandEncoder();

        rhi::RenderPassColorAttachment colorAttachment = {};
        colorAttachment.view = textureView;
        colorAttachment.loadOp = rhi::LoadOp::Clear;
        colorAttachment.storeOp = rhi::StoreOp::Store;
        colorAttachment.clearValue[0] = 0.0f;
        colorAttachment.clearValue[1] = 0.0f;
        colorAttachment.clearValue[2] = 0.0f;
        colorAttachment.clearValue[3] = 1.0f;

        rhi::RenderPassDesc renderPass = {};
        renderPass.colorAttachments = &colorAttachment;
        renderPass.colorAttachmentCount = 1;

        auto passEncoder = commandEncoder->beginRenderPass(renderPass);
        m_renderer.render(ImGui::GetDrawData(), passEncoder, fbWidth, fbHeight);
        passEncoder->end();

        gQueue->submit(commandEncoder->finish());
        // Wait for GPU to finish rendering before present. Required for D3D12 which
        // lacks the implicit semaphore synchronization that Vulkan provides between
        // acquireNextImage/present. Without this, the swapchain image may still be
        // in use when the next frame tries to render to it, causing flicker/corruption.
        gQueue->waitOnHost();
    }

private:
    // ========================================================================
    // Surface configuration
    // ========================================================================

    rhi::Format srgbToLinearFormat(rhi::Format format)
    {
        switch (format)
        {
        case rhi::Format::BGRA8UnormSrgb:
            return rhi::Format::BGRA8Unorm;
        case rhi::Format::BGRX8UnormSrgb:
            return rhi::Format::BGRX8Unorm;
        case rhi::Format::RGBA8UnormSrgb:
            return rhi::Format::RGBA8Unorm;
        default:
            return format;
        }
    }

    void configureSurface(int width, int height)
    {
        rhi::SurfaceConfig config = {};
        config.format = m_surfaceFormat;
        config.width = width;
        config.height = height;
        config.desiredImageCount = kSwapchainImageCount;
        config.vsync = true;
        gSurface->configure(config);
    }

    // ========================================================================
    // Model discovery
    // ========================================================================

    void discoverModels()
    {
        const char* knownDlls[] = {"flux-2", "stable-diffusion", nullptr};
        for (int i = 0; knownDlls[i]; i++)
        {
            ModelEntry entry;
            entry.dllName = knownDlls[i];
            m_models.push_back(entry);
        }

        int firstAvailable = -1;
        for (int i = 0; i < (int)m_models.size(); i++)
        {
            if (tryLoadModule(m_models[i]))
            {
                printf(
                    "Model available: %s (%s)\n",
                    m_models[i].info.displayName,
                    m_models[i].dllName);
                if (firstAvailable < 0)
                    firstAvailable = i;
            }
            else
            {
                printf("Model not found: %s\n", m_models[i].dllName);
            }
        }

        m_selectedModelIndex = firstAvailable;
        if (firstAvailable >= 0)
        {
            m_selectedResolutionIndex = m_models[firstAvailable].info.defaultResolutionIndex;
            m_selectedPrecisionIndex = m_models[firstAvailable].info.defaultPrecisionIndex;
            m_steps = m_models[firstAvailable].info.defaultSteps;
            m_guidanceScale = m_models[firstAvailable].info.defaultGuidanceScale;
        }
    }

    bool tryLoadModule(ModelEntry& entry)
    {
        Slang::SharedLibrary::Handle handle = nullptr;
        if (SLANG_FAILED(Slang::SharedLibrary::load(entry.dllName, handle)))
            return false;

        entry.api.getModelInfo = (decltype(entry.api.getModelInfo))
            Slang::SharedLibrary::findSymbolAddressByName(handle, "getModelInfo");
        entry.api.initModel = (decltype(entry.api.initModel))
            Slang::SharedLibrary::findSymbolAddressByName(handle, "initModel");
        entry.api.getContext = (decltype(entry.api.getContext))
            Slang::SharedLibrary::findSymbolAddressByName(handle, "getContext");
        entry.api.getOutputResolution = (decltype(entry.api.getOutputResolution))
            Slang::SharedLibrary::findSymbolAddressByName(handle, "getOutputResolution");
        entry.api.setOutputResolution = (decltype(entry.api.setOutputResolution))
            Slang::SharedLibrary::findSymbolAddressByName(handle, "setOutputResolution");
        entry.api.runInference = (decltype(entry.api.runInference))
            Slang::SharedLibrary::findSymbolAddressByName(handle, "runInference");
        entry.api.destroyModel = (decltype(entry.api.destroyModel))
            Slang::SharedLibrary::findSymbolAddressByName(handle, "destroyModel");

        if (!entry.api.initModel || !entry.api.runInference || !entry.api.destroyModel ||
            !entry.api.getOutputResolution || !entry.api.setOutputResolution ||
            !entry.api.getModelInfo)
        {
            Slang::SharedLibrary::unload(handle);
            return false;
        }

        entry.api.getModelInfo(&entry.info);
        entry.moduleHandle = handle;
        entry.available = true;
        return true;
    }

    void unloadAllModules()
    {
        for (auto& entry : m_models)
        {
            if (entry.moduleHandle)
            {
                Slang::SharedLibrary::unload(entry.moduleHandle);
                entry.moduleHandle = nullptr;
                entry.available = false;
            }
        }
    }

    // ========================================================================
    // Job submission
    // ========================================================================

    void submitGenerationJob()
    {
        if (m_selectedModelIndex < 0)
            return;
        auto& entry = m_models[m_selectedModelIndex];
        if (!entry.available)
            return;

        // Cancel any in-flight generation
        m_cancelToken.requestCancel();

        Job job;
        job.type = JobType::Inference;
        job.inference.modelIndex = m_selectedModelIndex;
        job.inference.resolution = getSelectedResolution();
        job.inference.precision = (entry.info.numPrecisionOptions > 0)
                                      ? entry.info.precisionOptions[m_selectedPrecisionIndex]
                                      : entry.info.precision;
        job.inference.prompt = !m_prompt.empty() ? m_prompt : "a beautiful sunset over mountains";
        job.inference.seed = (uint32_t)(m_seed < 0 ? 0 : m_seed);
        job.inference.steps = m_steps;
        job.inference.guidanceScale = m_guidanceScale;

        // Include reference image if enabled and loaded
        if (m_imagePromptEnabled && m_refImageDataFloat.getCount() > 0)
        {
            job.inference.refImageData.assign(
                m_refImageDataFloat.getBuffer(),
                m_refImageDataFloat.getBuffer() + m_refImageDataFloat.getCount());
            job.inference.refImageWidth = m_refImageWidth;
            job.inference.refImageHeight = m_refImageHeight;
        }

        m_jobQueue.push(job);
    }

    int getSelectedResolution()
    {
        if (m_selectedModelIndex < 0)
            return 512;
        auto& entry = m_models[m_selectedModelIndex];
        if (entry.info.numResolutionOptions > 1)
            return entry.info.resolutionOptions[m_selectedResolutionIndex];
        return entry.info.resolutionOptions[0];
    }

    // ========================================================================
    // UI helpers
    // ========================================================================

    void updateMouseCursor()
    {
#if SLANG_WINDOWS_FAMILY
        ImGuiMouseCursor imguiCursor = ImGui::GetMouseCursor();
        LPTSTR win32Cursor = IDC_ARROW;
        switch (imguiCursor)
        {
        case ImGuiMouseCursor_TextInput:
            win32Cursor = IDC_IBEAM;
            break;
        case ImGuiMouseCursor_ResizeAll:
            win32Cursor = IDC_SIZEALL;
            break;
        case ImGuiMouseCursor_ResizeEW:
            win32Cursor = IDC_SIZEWE;
            break;
        case ImGuiMouseCursor_ResizeNS:
            win32Cursor = IDC_SIZENS;
            break;
        case ImGuiMouseCursor_ResizeNESW:
            win32Cursor = IDC_SIZENESW;
            break;
        case ImGuiMouseCursor_ResizeNWSE:
            win32Cursor = IDC_SIZENWSE;
            break;
        case ImGuiMouseCursor_Hand:
            win32Cursor = IDC_HAND;
            break;
        case ImGuiMouseCursor_NotAllowed:
            win32Cursor = IDC_NO;
            break;
        default:
            win32Cursor = IDC_ARROW;
            break;
        }
        ::SetCursor(::LoadCursor(nullptr, win32Cursor));
#endif
    }

    void saveImage()
    {
        if (m_lastImageData.getCount() == 0 || m_outputWidth == 0 || m_outputHeight == 0)
            return;

        char const* filterPatterns[] = {"*.png"};
        char const* savePath =
            tinyfd_saveFileDialog("Save Image", "output.png", 1, filterPatterns, "PNG files");

        if (savePath)
        {
            writeImagePNG(savePath, m_outputWidth, m_outputHeight, 3, m_lastImageData);
            // Update status (direct, no lock needed -- UI thread only)
            std::lock_guard<std::mutex> lock(m_shared.mutex);
            m_shared.statusText = std::string("Saved to ") + savePath;
        }
    }

    void copyImageToClipboard()
    {
        if (m_lastImageData.getCount() == 0 || m_outputWidth == 0 || m_outputHeight == 0)
            return;

        // Convert float RGB [-1,1] to RGBA8
        int w = m_outputWidth;
        int h = m_outputHeight;
        std::vector<uint8_t> rgba((size_t)w * h * 4);
        for (int i = 0; i < w * h; i++)
        {
            float r = (m_lastImageData[i * 3 + 0] + 1.0f) * 0.5f;
            float g = (m_lastImageData[i * 3 + 1] + 1.0f) * 0.5f;
            float b = (m_lastImageData[i * 3 + 2] + 1.0f) * 0.5f;
            r = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
            g = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
            b = b < 0.0f ? 0.0f : (b > 1.0f ? 1.0f : b);
            rgba[i * 4 + 0] = (uint8_t)(r * 255.0f + 0.5f);
            rgba[i * 4 + 1] = (uint8_t)(g * 255.0f + 0.5f);
            rgba[i * 4 + 2] = (uint8_t)(b * 255.0f + 0.5f);
            rgba[i * 4 + 3] = 255;
        }

        if (writeClipboardImage(rgba.data(), w, h))
        {
            std::lock_guard<std::mutex> lock(m_shared.mutex);
            m_shared.statusText = "Copied image to clipboard";
        }
    }

    // ========================================================================
    // Image prompt helpers
    // ========================================================================

    // Process raw RGBA8 pixels into the reference image state (scale to fit, create texture).
    void setRefImageFromRGBA(const uint8_t* rgba, int w, int h)
    {
        // Compute target dimensions: scale proportionally to fit within 1M pixels,
        // then round down to multiple of 16.
        int dstW = w;
        int dstH = h;

        const int maxPixels = 1024 * 1024;
        if (dstW * dstH > maxPixels)
        {
            float scale = std::sqrt((float)maxPixels / (float)(dstW * dstH));
            dstW = (int)(dstW * scale);
            dstH = (int)(dstH * scale);
        }

        // Round to multiple of 16
        dstW = (dstW / 16) * 16;
        dstH = (dstH / 16) * 16;
        if (dstW < 16)
            dstW = 16;
        if (dstH < 16)
            dstH = 16;

        m_refImageWidth = dstW;
        m_refImageHeight = dstH;

        // Bilinear scale RGBA8 for preview texture
        resizeImageBilinear(rgba, w, h, m_refImagePixelsRGBA, dstW, dstH);

        // Convert RGBA8 to float RGB [0,1] for inference
        m_refImageDataFloat.setCount((Index)dstW * dstH * 3);
        for (Index i = 0; i < (Index)dstW * dstH; i++)
        {
            m_refImageDataFloat[i * 3 + 0] = m_refImagePixelsRGBA[i * 4 + 0] / 255.0f;
            m_refImageDataFloat[i * 3 + 1] = m_refImagePixelsRGBA[i * 4 + 1] / 255.0f;
            m_refImageDataFloat[i * 3 + 2] = m_refImagePixelsRGBA[i * 4 + 2] / 255.0f;
        }

        // Create GPU texture for preview
        rhi::TextureDesc texDesc = {};
        texDesc.type = rhi::TextureType::Texture2D;
        texDesc.size.width = dstW;
        texDesc.size.height = dstH;
        texDesc.size.depth = 1;
        texDesc.mipCount = 1;
        texDesc.format = rhi::Format::RGBA8Unorm;
        texDesc.usage = rhi::TextureUsage::ShaderResource;

        rhi::SubresourceData subresource = {};
        subresource.data = m_refImagePixelsRGBA.getBuffer();
        subresource.rowPitch = dstW * 4;
        subresource.slicePitch = subresource.rowPitch * dstH;

        m_refImageTexture = gDevice->createTexture(texDesc, &subresource);
        m_refImageTextureView = gDevice->createTextureView(m_refImageTexture, {});
    }

    void loadRefImageFromFile()
    {
        char const* filterPatterns[] = {"*.png", "*.jpg", "*.jpeg", "*.bmp"};
        char const* filePath =
            tinyfd_openFileDialog("Load Reference Image", "", 4, filterPatterns, "Image files", 0);
        if (!filePath)
            return;

        int imgW = 0, imgH = 0, imgChannels = 0;
        unsigned char* pixels = stbi_load(filePath, &imgW, &imgH, &imgChannels, 4); // Force RGBA
        if (!pixels)
        {
            std::lock_guard<std::mutex> lock(m_shared.mutex);
            m_shared.statusText = std::string("Failed to load: ") + filePath;
            return;
        }

        setRefImageFromRGBA(pixels, imgW, imgH);
        stbi_image_free(pixels);

        std::lock_guard<std::mutex> lock(m_shared.mutex);
        m_shared.statusText = std::string("Loaded reference: ") + std::to_string(m_refImageWidth) +
                              "x" + std::to_string(m_refImageHeight);
    }

    void pasteRefImageFromClipboard()
    {
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        if (!readClipboardImage(rgba, w, h) || w <= 0 || h <= 0)
        {
            std::lock_guard<std::mutex> lock(m_shared.mutex);
            m_shared.statusText = "No image in clipboard";
            return;
        }

        setRefImageFromRGBA(rgba.data(), w, h);

        std::lock_guard<std::mutex> lock(m_shared.mutex);
        m_shared.statusText = std::string("Pasted reference: ") + std::to_string(m_refImageWidth) +
                              "x" + std::to_string(m_refImageHeight);
    }

    void copyOutputToRefImage()
    {
        if (m_lastImageData.getCount() == 0 || m_outputWidth == 0 || m_outputHeight == 0)
            return;

        // Convert float RGB [-1,1] to RGBA8
        int w = m_outputWidth;
        int h = m_outputHeight;
        std::vector<uint8_t> rgba((size_t)w * h * 4);
        for (int i = 0; i < w * h; i++)
        {
            float r = (m_lastImageData[i * 3 + 0] + 1.0f) * 0.5f;
            float g = (m_lastImageData[i * 3 + 1] + 1.0f) * 0.5f;
            float b = (m_lastImageData[i * 3 + 2] + 1.0f) * 0.5f;
            r = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
            g = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
            b = b < 0.0f ? 0.0f : (b > 1.0f ? 1.0f : b);
            rgba[i * 4 + 0] = (uint8_t)(r * 255.0f + 0.5f);
            rgba[i * 4 + 1] = (uint8_t)(g * 255.0f + 0.5f);
            rgba[i * 4 + 2] = (uint8_t)(b * 255.0f + 0.5f);
            rgba[i * 4 + 3] = 255;
        }

        setRefImageFromRGBA(rgba.data(), w, h);

        std::lock_guard<std::mutex> lock(m_shared.mutex);
        m_shared.statusText = "Copied output to reference image";
    }

    void clearRefImage()
    {
        m_refImagePixelsRGBA.clear();
        m_refImageDataFloat.clear();
        m_refImageWidth = 0;
        m_refImageHeight = 0;
        m_refImageTexture = nullptr;
        m_refImageTextureView = nullptr;
    }

    void applyDpiScale(int dpi)
    {
        const float dpiScale = dpi > 0 ? (float)dpi / 96.0f : 1.0f;
        float fontSize = 22.0f * dpiScale;
        ImGuiIO& io = ImGui::GetIO();
        io.Fonts->Clear();

        const char* fontPaths[] = {
            "C:\\Windows\\Fonts\\msyh.ttc",
            "C:\\Windows\\Fonts\\simsun.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            nullptr};
        bool loaded = false;
        for (int i = 0; fontPaths[i]; i++)
        {
            if (Slang::File::exists(fontPaths[i]))
            {
                io.FontDefault = io.Fonts->AddFontFromFileTTF(
                    fontPaths[i],
                    fontSize,
                    nullptr,
                    io.Fonts->GetGlyphRangesChineseFull());
                loaded = true;
                break;
            }
        }
        if (!loaded)
        {
            ImFontConfig fontConfig;
            fontConfig.SizePixels = fontSize;
            io.FontDefault = io.Fonts->AddFontDefault(&fontConfig);
        }

        io.Fonts->Build();
        m_renderer.rebuildFontAtlas();
        m_lastDpi = dpi;
    }

    // ========================================================================
    // Member variables
    // ========================================================================

    ImGuiSlangRenderer m_renderer;
    int64_t m_lastFrameTime = 0;
    std::string m_prompt;
    int m_lastDpi = 96;
    rhi::Format m_surfaceFormat = rhi::Format::BGRA8Unorm;
    bool m_surfaceReady = false;

    // Models (read-only after discoverModels, safe to share with worker)
    std::vector<ModelEntry> m_models;
    int m_selectedModelIndex = -1;
    int m_selectedResolutionIndex = 0;
    int m_selectedPrecisionIndex = 0;

    // Generation settings (UI thread only)
    int m_seed = 42;
    int m_steps = 4;
    float m_guidanceScale = 0.0f;
    int m_samplePromptIndex = 0;

    // Output (UI thread only, updated from shared state)
    Slang::ComPtr<rhi::ITexture> m_outputTexture;
    Slang::ComPtr<rhi::ITextureView> m_outputTextureView;
    int m_outputWidth = 0;
    int m_outputHeight = 0;
    List<float> m_lastImageData; // Float32 RGB [-1,1] from last generation

    // Image prompt (UI thread only)
    bool m_imagePromptEnabled = false;
    List<uint8_t> m_refImagePixelsRGBA; // RGBA8 for texture upload
    List<float> m_refImageDataFloat;    // Float32 RGB [0,1] for DiffusionRunParams
    int m_refImageWidth = 0;
    int m_refImageHeight = 0;
    Slang::ComPtr<rhi::ITexture> m_refImageTexture;
    Slang::ComPtr<rhi::ITextureView> m_refImageTextureView;

    // Worker thread infrastructure
    JobQueue m_jobQueue;
    SharedState m_shared;
    CancellationToken m_cancelToken;
    std::thread m_workerThread;

public:
    rhi::DeviceType m_workerDeviceType = rhi::DeviceType::Vulkan;
    bool m_useTensorCore = true;
    bool m_printProfileStats = false;
};

static int diffusionStudioMain(int argc, char** argv)
{
    DiffusionStudioApp app;

    // Parse --device=cuda|vk (default: Vulkan)
    for (int i = 1; i < argc; i++)
    {
        if (strncmp(argv[i], "--device=", 9) == 0)
        {
            const char* val = argv[i] + 9;
            if (strcmp(val, "cuda") == 0)
                app.m_workerDeviceType = rhi::DeviceType::CUDA;
            else if (strcmp(val, "vk") == 0)
                app.m_workerDeviceType = rhi::DeviceType::Vulkan;
            else
            {
                fprintf(stderr, "Unknown device type: %s (use 'cuda' or 'vk')\n", val);
                return 1;
            }
        }
        else if (strcmp(argv[i], "--no-coopmat") == 0)
        {
            app.m_useTensorCore = false;
        }
        else if (strcmp(argv[i], "--profile") == 0)
        {
            app.m_printProfileStats = true;
        }
    }

    if (SLANG_FAILED(app.initialize()))
        return 1;

    platform::Application::run(app.getWindow());
    app.finalize();
    return 0;
}

int main(int argc, char** argv)
{
    platform::Application::init();
    int result = diffusionStudioMain(argc, argv);
    platform::Application::dispose();
    slang::shutdown();
    GFX_DUMP_LEAK

    return result;
}
