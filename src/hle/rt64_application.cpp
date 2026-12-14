//
// RT64
//

#include "rt64_application.h"
#include "rt64_rs64_config.h"
#include "common/rt64_rs64_env.h"
#include "hle/rt64_rs64_host.h"
#include "rhi/rt64_render_hooks.h"

#include <cinttypes>
#include <filesystem>

#include "common/rt64_dynamic_libraries.h"
#include "common/rt64_elapsed_timer.h"
#include "common/rt64_math.h"

#if RT_ENABLED
#   include "res/bluenoise/LDR_64_64_64_RGB1.h"
#endif

//#define LOG_DISPLAY_LISTS

namespace plume {
    // External functions to create the backends.
    extern std::unique_ptr<RenderInterface> CreateD3D12Interface();
    extern void D3D12PinResident(RenderDevice *device, RenderBuffer **buffers, uint32_t count);
    extern std::unique_ptr<RenderInterface> CreateD3D11Interface();
    extern std::unique_ptr<RenderInterface> CreateMetalInterface();
#if defined(PLUME_WEBGPU_ENABLED)
    extern std::unique_ptr<RenderInterface> CreateWebGPUInterface();
#elif defined(RT64_SDL_WINDOW_VULKAN)
    extern std::unique_ptr<RenderInterface> CreateVulkanInterface(RenderWindow renderWindow);
#else
    extern std::unique_ptr<RenderInterface> CreateVulkanInterface();
#endif
}

namespace RT64 {
    // Constants

    // The browser build has no Vulkan: its "Vulkan" choice is WebGPU, which takes the same SPIR-V.
    static std::unique_ptr<RenderInterface> CreateVulkanInterfaceWrapper(RenderWindow renderWindow) {
#if defined(PLUME_WEBGPU_ENABLED)
        return plume::CreateWebGPUInterface();
#elif defined(RT64_SDL_WINDOW_VULKAN)
        return plume::CreateVulkanInterface(renderWindow);
#else
        return plume::CreateVulkanInterface();
#endif
    }

    // Application::Core

    VI Application::Core::decodeVI() const {
        VI vi;
        vi.status.word = *VI_STATUS_REG;
        vi.origin = (*VI_ORIGIN_REG) & 0xFFFFFFU;
        vi.width = (*VI_WIDTH_REG) & 0xFFFU;
        vi.intr = (*VI_INTR_REG) & 0x3FF;
        vi.vCurrentLine = (*VI_V_CURRENT_LINE_REG) & 0x3FF;
        vi.burst.word = *VI_TIMING_REG;
        vi.vSync = (*VI_V_SYNC_REG) & 0x3FF;
        vi.hSync.word = *VI_H_SYNC_REG;
        vi.leap.word = *VI_LEAP_REG;
        vi.hRegion.word = *VI_H_START_REG;
        vi.vRegion.word = *VI_V_START_REG;
        vi.vBurst.word = *VI_V_BURST_REG;
        vi.xTransform.word = *VI_X_SCALE_REG;
        vi.yTransform.word = *VI_Y_SCALE_REG;
        return vi;
    }

    // Application

    Application::Application(const Core &core, const ApplicationConfiguration &appConfig) {
        Timer::initialize();
        FileDialog::initialize();

        this->core = core;
        this->appConfig = appConfig;

        frameCounter = 0;
        threadsAvailable = std::max(std::thread::hardware_concurrency(), 1U);
        freeCamClearQueued = false;

        if (appConfig.detectDataPath) {
            this->appConfig.dataPath = userPaths.detectDataPath(appConfig.appId);
        }

        userPaths.setupPaths(this->appConfig.dataPath);

        // Open the log if we're able to access the directory.
        if (!userPaths.isEmpty() && checkDirectoryCreated(userPaths.dataPath)) {
            RT64_LOG_OPEN(userPaths.logPath.c_str());
        }
    }

    Application::SetupResult Application::setup(uint32_t threadId) {
#   ifdef _WIN32
        if (!DynamicLibraries::load()) {
            fprintf(stderr, "Failed to load dynamic libraries. Make sure the dependencies are next to the Plugin's DLL.\n");
            return SetupResult::Success;
        }
#   endif

        // Attempt to load the configuration. If it couldn't be loaded, save a new file instead.
        if (!loadConfiguration()) {
            saveConfiguration();
        }

        // Create the interpreter and its associated state.
        interpreter = std::make_unique<Interpreter>();
        state = std::make_unique<State>(core.RDRAM, core.MI_INTR_REG, core.checkInterrupts);
        interpreter->setup(state.get());

#   if SCRIPT_ENABLED
        // Create the script API and library and check if there's a compatible game script with the current ROM.
        scriptAPI = std::make_unique<ScriptAPI>(this);
        if (!userPaths.isEmpty() && checkDirectoryCreated(userPaths.gamesPath)) {
            currentScript = scriptLibrary.loadGameScript(scriptAPI.get());
            if ((currentScript != nullptr) && !currentScript->initialize()) {
                fprintf(stderr, "Failed to initialize game script.\n");
                currentScript.reset();
            }
        }
#   endif

        // Create the application window.
        const char *windowTitle = "RT64";
        appWindow = std::make_unique<ApplicationWindow>();
        if (core.window != RenderWindow{}) {
            appWindow->setup(core.window, this, threadId);
        }
        else {
            appWindow->setup(windowTitle, this);
        }

        // Detect refresh rate from the display the window is located at.
        appWindow->detectRefreshRate();

        // Resolve the graphics API option in case it's automatic.
        chosenGraphicsAPI = UserConfiguration::resolveGraphicsAPI(userConfig.graphicsAPI);
        const char *apiReason = (userConfig.graphicsAPI != UserConfiguration::GraphicsAPI::Automatic) ? "saved choice" : "default";
#   ifdef _WIN32
        if ((userConfig.graphicsAPI == UserConfiguration::GraphicsAPI::Automatic) && (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::Vulkan)) {
            apiReason = "Wine";
        }
#   endif

#   ifdef _WIN32
        // Windows falls back to the other API option in case of failure, and then to D3D11 for older GPUs, for an explicit choice too so a saved one that fails still starts.
#       ifdef PLUME_D3D11_ENABLED
        const uint32_t CreationAttempts = 3;
#       else
        const uint32_t CreationAttempts = 2;
#       endif
#   else
        const uint32_t CreationAttempts = 1;
#   endif

        for (uint32_t creationAttempt = 0; (creationAttempt < CreationAttempts) && (device == nullptr); creationAttempt++) {
#       ifdef _WIN32
            if (creationAttempt == 1) {
                if (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D12) {
                    fprintf(stderr, "Unable to initialize a D3D12 device. Falling back to Vulkan.\n");
                    chosenGraphicsAPI = UserConfiguration::GraphicsAPI::Vulkan;
                    apiReason = "D3D12 failed";
                }
                else if (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::Vulkan) {
                    fprintf(stderr, "Unable to initialize a Vulkan device. Falling back to D3D12.\n");
                    chosenGraphicsAPI = UserConfiguration::GraphicsAPI::D3D12;
                    apiReason = "Vulkan failed";
                }

                renderInterface.reset();
            }
            else if (creationAttempt == 2) {
                fprintf(stderr, "Unable to initialize a D3D12 or Vulkan device. Falling back to D3D11.\n");
                chosenGraphicsAPI = UserConfiguration::GraphicsAPI::D3D11;
                apiReason = "D3D12 and Vulkan failed";
                renderInterface.reset();
            }
#       endif

            // Create a render interface with the preferred backend.
            switch (chosenGraphicsAPI) {
            case UserConfiguration::GraphicsAPI::D3D12:
#       ifdef _WIN32
                renderInterface = CreateD3D12Interface();
                break;
#       else
                fprintf(stderr, "D3D12 is not supported on this platform. Please select a different Graphics API.\n");
                return SetupResult::InvalidGraphicsAPI;
#       endif
            case UserConfiguration::GraphicsAPI::D3D11:
#       ifdef PLUME_D3D11_ENABLED
                renderInterface = CreateD3D11Interface();
                break;
#       else
                fprintf(stderr, "D3D11 is not supported on this platform. Please select a different Graphics API.\n");
                return SetupResult::InvalidGraphicsAPI;
#       endif
            case UserConfiguration::GraphicsAPI::Metal:
#       ifdef __APPLE__
                renderInterface = CreateMetalInterface();
                break;
#       else
                fprintf(stderr, "Metal is not supported on this platform. Please select a different Graphics API.\n");
                return SetupResult::InvalidGraphicsAPI;
#       endif
            case UserConfiguration::GraphicsAPI::Vulkan:
                renderInterface = CreateVulkanInterfaceWrapper(appWindow->windowHandle);
                break;
            default:
                fprintf(stderr, "Unknown Graphics API specified in configuration.\n");
                return SetupResult::InvalidGraphicsAPI;
            }

            if (renderInterface != nullptr) {
                // Create the render device.
                device = renderInterface->createDevice();
            }
        }

        if (renderInterface == nullptr) {
            fprintf(stderr, "Unable to initialize graphics API.\n");
            return SetupResult::GraphicsAPINotFound;
        }

        if (device == nullptr) {
            fprintf(stderr, "Unable to find compatible graphics device.\n");
            return SetupResult::GraphicsDeviceNotFound;
        }

        // ROGUESQ_GPU_BALLAST_MB=<n>: hold n MB of VRAM in 256 MB buffers for the device's lifetime, leaving the game what a smaller or busier card would.
        static const uint64_t s_ballastMB = []() {
            const char *v = std::getenv("ROGUESQ_GPU_BALLAST_MB");
            return (v != nullptr) ? uint64_t(std::strtoull(v, nullptr, 10)) : uint64_t(0);
        }();
        vramBallast.clear();
        for (uint64_t mb = 0; mb < s_ballastMB; mb += 256) {
            std::unique_ptr<RenderBuffer> chunk = device->createBuffer(RenderBufferDesc::DefaultBuffer(std::min<uint64_t>(256, s_ballastMB - mb) << 20));
            if (chunk == nullptr) {
                break;
            }
            vramBallast.emplace_back(std::move(chunk));
        }
        if (s_ballastMB > 0) {
            fprintf(stderr, "[gpu-mem] ballast: holding %llu MB of VRAM\n", (unsigned long long)vramBallast.size() * 256ULL);
        }

#if defined(_WIN32)
        // Pinned on D3D12, or Windows pages the idle ballast out first and the game keeps its memory.
        if (!vramBallast.empty() && (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D12)) {
            std::vector<RenderBuffer *> pinned;
            for (const auto &chunk : vramBallast) {
                pinned.push_back(chunk.get());
            }
            D3D12PinResident(device.get(), pinned.data(), uint32_t(pinned.size()));
        }
#endif

        // Print device information to console.
        RenderDeviceDescription deviceDescription = device->getDescription();
        fprintf(stdout, "Device Name: %s\n", deviceDescription.name.c_str());
        fprintf(stdout, "Device Vendor: 0x%X\n", static_cast<unsigned>(deviceDescription.vendor));
        fprintf(stdout, "Driver Version: 0x%" PRIx64 "\n", deviceDescription.driverVersion);

        // Detect if the application should use hardware resolve or not.
        bool usesHardwareResolve = (userConfig.hardwareResolve != UserConfiguration::HardwareResolve::Disabled);

        // Driver workarounds.
        bool automaticGraphicsAPI = (userConfig.graphicsAPI == UserConfiguration::GraphicsAPI::Automatic);
        bool forceVulkanForCompatibility = false;
        if (deviceDescription.vendor == RenderDeviceVendor::NVIDIA) {
            if (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D12) {
                if (usesHardwareResolve) {
                    // MSAA Resolve in D3D12 is broken since 565.90. During Resolve operations, the contents from unrelated graphics commands in a queue can leak to other commands
                    // being run in a different queue even if the resources aren't shared at all. The workaround is to disable hardware resolve and use rasterization instead.
                    const uint64_t BrokenNVIDIADriverD3D12 = 0x00200000000f19be; // 565.90
                    const uint64_t FixedNVIDIADriverD3D12 = UINT64_MAX; // No driver is known to fix the issue at the moment.
                    if ((deviceDescription.driverVersion >= BrokenNVIDIADriverD3D12) && (deviceDescription.driverVersion < FixedNVIDIADriverD3D12) && (userConfig.hardwareResolve == UserConfiguration::HardwareResolve::Automatic)) {
                        usesHardwareResolve = false;
                    }
                }

                if (automaticGraphicsAPI) {
                    // Driver 475.14 or below seems to have much better performance in Vulkan, almost twice as fast on a GT 730. The workaround is we switch to Vulkan.
                    // The reason behind this performance difference is currently unknown and doesn't show up in newer drivers or hardware.
                    const uint64_t UnderperformingNVIDIADriverD3D12 = 0x001e0000000e1d5a; // 475.14
                    if (deviceDescription.driverVersion <= UnderperformingNVIDIADriverD3D12) {
                        forceVulkanForCompatibility = true;
                    }
                }
            }
        }
        else if (deviceDescription.vendor == RenderDeviceVendor::AMD) {
            if (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D12) {
                const uint64_t BrokenAMDDriverD3D12 = 0x1800142B080004; // Jan 2019
                if (deviceDescription.driverVersion <= BrokenAMDDriverD3D12) {
                    forceVulkanForCompatibility = true;
                }
                else if (automaticGraphicsAPI) {
                    // AMD's D3D12 drivers crash at startup or draw wireframe artifacts on integrated GPUs (Z1 Extreme, Vega) and RDNA3, which Vulkan avoids. Integrated GPUs
                    // name themselves "AMD Radeon(TM) Graphics", so no name check can single them out.
                    forceVulkanForCompatibility = true;
                }
            }
        }
        else if (deviceDescription.vendor == RenderDeviceVendor::INTEL) {
            if (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D12) {
                // End of life driver for Intel 6th Gen Processor Graphics. D3D12 fails with DXGI_ERROR_DEVICE_REMOVED after running a display list in RT64. Vulkan has been reported to work fine on this driver.
                const uint64_t BrokenIntelDriverD3D12 = 0x1F000000650843; // 31.0.101.2115
                if (deviceDescription.driverVersion <= BrokenIntelDriverD3D12) {
                    forceVulkanForCompatibility = true;
                }
            }
        }
        
        // The D3D12 device stays when Vulkan doesn't start, since the workaround now covers every AMD GPU in automatic mode.
        if (forceVulkanForCompatibility) {
            std::unique_ptr<RenderInterface> vulkanInterface = CreateVulkanInterfaceWrapper(appWindow->windowHandle);
            std::unique_ptr<RenderDevice> vulkanDevice = (vulkanInterface != nullptr) ? vulkanInterface->createDevice() : nullptr;
            if (vulkanDevice != nullptr) {
                fprintf(stdout, "Falling back to Vulkan due to device workaround.\n");
                device = std::move(vulkanDevice);
                renderInterface = std::move(vulkanInterface);
                chosenGraphicsAPI = UserConfiguration::GraphicsAPI::Vulkan;
                deviceDescription = device->getDescription();
                apiReason = "driver workaround";
            }
            else {
                fprintf(stderr, "Vulkan didn't start for the device workaround, staying on D3D12.\n");
                apiReason = "driver workaround, Vulkan failed";
            }
        }

        fprintf(stderr, "[gfx] graphics API: %s -> %s (%s), GPU \"%s\", driver 0x%" PRIx64 "\n", nlohmann::json(userConfig.graphicsAPI).get<std::string>().c_str(), nlohmann::json(chosenGraphicsAPI).get<std::string>().c_str(), apiReason, deviceDescription.name.c_str(), deviceDescription.driverVersion);

        // Without the ubershader draws wait for their specialized shaders; texture slots imply it, ROGUESQ_UBERSHADER=0 forces it for testing.
        textureSlots = UsesTextureSlots(chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D11, chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D12, device->getCapabilities());
        skipUbershader = textureSlots || !rs64env::on("ROGUESQ_UBERSHADER", true);
        if (skipUbershader) {
            fprintf(stderr, "[RT64] ubershader off%s: draws wait for their specialized shaders\n", textureSlots ? " (texture slots)" : "");
        }

        // Detect if the application should use HDR framebuffers or not.
        bool usesHDR;
        switch (userConfig.internalColorFormat) {
        case UserConfiguration::InternalColorFormat::High:
            usesHDR = true;
            break;
        case UserConfiguration::InternalColorFormat::Automatic:
            usesHDR = device->getCapabilities().preferHDR;
            break;
        case UserConfiguration::InternalColorFormat::Standard:
        default:
            usesHDR = false;
            break;
        }

        // Call the init hook if one was attached.
        RenderHookInit *initHook = GetRenderHookInit();
        if (initHook != nullptr) {
            initHook(renderInterface.get(), device.get());
        }

        // Create all the render workers.
        drawDataUploader = std::make_unique<BufferUploader>(device.get());
        transformsUploader = std::make_unique<BufferUploader>(device.get());
        tilesUploader = std::make_unique<BufferUploader>(device.get());
        workloadExtrasUploader = std::make_unique<BufferUploader>(device.get());
        workloadVelocityUploader = std::make_unique<BufferUploader>(device.get());
        workloadTilesUploader = std::make_unique<BufferUploader>(device.get());
        // RS64: the display list walk waits for this queue's small native-resolution render, so the GPU schedules it ahead of the full screen render.
        framebufferGraphicsWorker = std::make_unique<RenderWorker>(device.get(), "Framebuffer Graphics", RenderCommandListType::DIRECT, true);
        textureDirectWorker = std::make_unique<RenderWorker>(device.get(), "Texture Direct", RenderCommandListType::DIRECT);
        textureCopyWorker = std::make_unique<RenderWorker>(device.get(), "Texture Copy", RenderCommandListType::COPY);
        workloadGraphicsWorker = std::make_unique<RenderWorker>(device.get(), "Workload Graphics", RenderCommandListType::DIRECT);
        presentGraphicsWorker = std::make_unique<RenderWorker>(device.get(), "Present Graphics", RenderCommandListType::DIRECT);

        // Create the swap chain with the texture count specified from the configuration.
        RenderSwapChainDesc swapChainDesc;
        swapChainDesc.renderWindow = appWindow->windowHandle;
        swapChainDesc.format = SwapChainFormat;
        swapChainDesc.textureCount = (userConfig.displayBuffering == UserConfiguration::DisplayBuffering::Triple) ? 3 : 2;
        const bool hdrApi = (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D12) || (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::D3D11) || (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::Vulkan);
        const int hdrRequest = rs64lights::hdrConfig().request.load();
        if (hdrApi && (hdrRequest > 0) && (hdrRequest <= int(RenderSwapChainColorSpace::HDR10))) {
            swapChainDesc.colorSpace = RenderSwapChainColorSpace(hdrRequest);
        }

        // Enable present wait if supported by the device. We specify a max latency of 1 as we use it to wait right before the next
        // presentation call is issued.
        // 
        // FIXME: RT64 used to have an error where the swap chain's wait() function would wait for one extra frame under Vulkan. When
        // updating to using plume, this was corrected, but it exposed an issue with NVIDIA drivers (since 580.105.08 only on Linux)
        // where the wait() will take far more time than expected and cause stuttering. While this seems to work fine everywhere else,
        // we stick to the pre-plume approach to be safe.
        if (device->getCapabilities().presentWait) {
            swapChainDesc.maxFrameLatency = (chosenGraphicsAPI == UserConfiguration::GraphicsAPI::Vulkan) ? 2 : 1;
            swapChainDesc.enablePresentWait = true;
        }

        swapChain = presentGraphicsWorker->commandQueue->createSwapChain(swapChainDesc);
        swapChain->setVsyncEnabled(userConfig.vsync);
        rs64lights::hdrConfig().offered.store(hdrApi ? swapChain->getOfferedColorSpaces() : 0U);
        if (swapChainDesc.colorSpace != RenderSwapChainColorSpace::SRGB) {
            fprintf(stderr, "[hdr] output: %s\n", rs64lights::hdrSpaceName(int(swapChain->getColorSpace())));
        }

        // Before configuring multisampling, make sure the device actually supports it for the formats we'll use. If it doesn't, turn off antialiasing in the configuration.
        const RenderSampleCounts colorSampleCounts = device->getSampleCountsSupported(RenderTarget::colorBufferFormat(usesHDR));
        const RenderSampleCounts depthSampleCounts = device->getSampleCountsSupported(RenderTarget::depthBufferFormat());
        const RenderSampleCounts commonSampleCounts = colorSampleCounts & depthSampleCounts;
        if ((commonSampleCounts & userConfig.msaaSampleCount()) == 0) {
            userConfig.antialiasing = UserConfiguration::Antialiasing::None;
        }

        // Create the shader library.
        const RenderMultisampling multisampling = RasterShader::generateMultisamplingPattern(userConfig.msaaSampleCount(), device->getCapabilities().sampleLocations);
        shaderLibrary = std::make_unique<ShaderLibrary>(usesHDR, usesHardwareResolve);
        shaderLibrary->textureSlots = textureSlots;
        shaderLibrary->setupCommonShaders(renderInterface.get(), device.get());
        shaderLibrary->setupMultisamplingShaders(renderInterface.get(), device.get(), multisampling);

        // Ray tracing saved as on: built during the boot, so the first mission has it.
        if (device->getCapabilities().rayQuery && rs64lights::sceneCaptureEnabled(rs64lights::config())) {
            shaderLibrary->rs64Traced->start();
        }

        // Create the shader caches.
        // Estimate the amount of shader compiler threads by trying to use about half of the system's available threads.
        // We need the ubershader pipelines done as soon as possible, so we use a different thread count that demands more of the system.
        const uint32_t rasterShaderThreads = std::max(threadsAvailable / 2U, 1U);
        const uint32_t ubershaderThreads = uint32_t(std::max(int(threadsAvailable) - 2, 1));
        rasterShaderCache = std::make_unique<RasterShaderCache>(rasterShaderThreads, ubershaderThreads);
        rasterShaderCache->setup(device.get(), renderInterface->getCapabilities().shaderFormat, shaderLibrary.get(), multisampling, textureSlots, skipUbershader, appConfig.shaderComboList);

#   if RT_ENABLED
        if (device->getCapabilities().raytracing) {
            rtShaderCache = std::make_unique<RaytracingShaderCache>(device.get(), renderInterface->getCapabilities().shaderFormat, shaderLibrary.get());
        }
#   endif

        // Create the texture cache.
        const uint32_t textureCacheThreads = std::max(threadsAvailable / 4U, 1U);
        textureCache = std::make_unique<TextureCache>(textureDirectWorker.get(), textureCopyWorker.get(), textureCacheThreads, shaderLibrary.get());

        // Compute the approximate pool for texture replacements from the dedicated video memory.
        const uint64_t MinimumTexturePoolSize = 512 * 1024 * 1024;
        uint64_t texturePoolSize = std::max((deviceDescription.dedicatedVideoMemory * 2) / 3, MinimumTexturePoolSize);
        textureCache->setReplacementPoolMaxSize(texturePoolSize);

#   if RT_ENABLED
        // Create the blue noise texture, upload it and wait for it to finish.
        std::unique_ptr<RenderBuffer> blueNoiseUploadBuffer;
        {
            RenderWorkerExecution execution(workloadGraphicsWorker.get());
            TextureCache::setRGBA32(&blueNoiseTexture, workloadGraphicsWorker->device, workloadGraphicsWorker->commandList.get(), LDR_64_64_64_RGB1_BGRA8, int(sizeof(LDR_64_64_64_RGB1_BGRA8)), 512, 512, 512 * 4, blueNoiseUploadBuffer);
        }

        blueNoiseUploadBuffer.reset();
#   endif

        // Create the queues.
        workloadQueue = std::make_unique<WorkloadQueue>();
        presentQueue = std::make_unique<PresentQueue>();

        // Create the shared resources for the queues.
        sharedQueueResources = std::make_unique<SharedQueueResources>();
        sharedQueueResources->setUserConfig(userConfig, false);
        sharedQueueResources->setEmulatorConfig(emulatorConfig);
        sharedQueueResources->setEnhancementConfig(enhancementConfig);
        sharedQueueResources->setSwapChainSize(swapChain->getWidth(), swapChain->getHeight());
        sharedQueueResources->setSwapChainRate(appWindow->getRefreshRate());
        sharedQueueResources->renderTargetManager.setMultisampling(multisampling);
        sharedQueueResources->renderTargetManager.setUsesHDR(usesHDR);

        WorkloadQueue::External workloadExt;
        workloadExt.device = device.get();
        workloadExt.workloadGraphicsWorker = workloadGraphicsWorker.get();
        workloadExt.workloadExtrasUploader = workloadExtrasUploader.get();
        workloadExt.workloadVelocityUploader = workloadVelocityUploader.get();
        workloadExt.workloadTilesUploader = workloadTilesUploader.get();
        workloadExt.presentQueue = presentQueue.get();
        workloadExt.sharedResources = sharedQueueResources.get();
        workloadExt.rasterShaderCache = rasterShaderCache.get();
        workloadExt.textureCache = textureCache.get();
        workloadExt.shaderLibrary = shaderLibrary.get();
        workloadExt.createdGraphicsAPI = chosenGraphicsAPI;
#   if RT_ENABLED
        workloadExt.rtShaderCache = rtShaderCache.get();
        workloadExt.blueNoiseTexture = blueNoiseTexture.texture.get();
#   endif
        workloadQueue->setup(workloadExt);

        PresentQueue::External presentExt;
        presentExt.appWindow = appWindow.get();
        presentExt.device = device.get();
        presentExt.swapChain = swapChain.get();
        presentExt.presentGraphicsWorker = presentGraphicsWorker.get();
        presentExt.workloadQueue = workloadQueue.get();
        presentExt.sharedResources = sharedQueueResources.get();
        presentExt.shaderLibrary = shaderLibrary.get();
        presentExt.createdGraphicsAPI = chosenGraphicsAPI;
        presentQueue->setup(presentExt);

        // Configure the state to use all the created components.
        State::External stateExt;
        stateExt.app = this;
        stateExt.appWindow = appWindow.get();
        stateExt.interpreter = interpreter.get();
        stateExt.device = device.get();
        stateExt.swapChain = swapChain.get();
        stateExt.framebufferGraphicsWorker = framebufferGraphicsWorker.get();
        stateExt.shaderLibrary = shaderLibrary.get();
        stateExt.drawDataUploader = drawDataUploader.get();
        stateExt.transformsUploader = transformsUploader.get();
        stateExt.tilesUploader = tilesUploader.get();
        stateExt.workloadQueue = workloadQueue.get();
        stateExt.presentQueue = presentQueue.get();
        stateExt.sharedQueueResources = sharedQueueResources.get();
        stateExt.rasterShaderCache = rasterShaderCache.get();
        stateExt.textureCache = textureCache.get();
        stateExt.emulatorConfig = &emulatorConfig;
        stateExt.enhancementConfig = &enhancementConfig;
        stateExt.userConfig = &userConfig;
        stateExt.dlApiProfiler = &dlApiProfiler;
        stateExt.screenApiProfiler = &screenApiProfiler;
        stateExt.createdGraphicsAPI = chosenGraphicsAPI;
#   if RT_ENABLED
        stateExt.rtConfig = &rtConfig;
#   endif
        state->setup(stateExt);

        // Set up the RDP
        state->rdp->setGBI();

        return SetupResult::Success;
    }

    Application::~Application() {}

    void Application::processDisplayLists(uint8_t *memory, uint32_t dlStartAddress, uint32_t dlEndAddress, bool isHLE) {
        if (state->debuggerInspector.paused) {
            // TODO: It'd be necessary to parse the display list to see if it actually does a fullSync before sending the interrupt.
            state->dpInterrupt();
        }
        else {
            if (isHLE) {
                dlApiProfiler.logAndRestart();
            }

#   ifdef LOG_DISPLAY_LISTS
            RT64_LOG_PRINTF("Application::processDisplayLists(0x%X, 0x%X)", dlStartAddress, dlEndAddress);
#   endif

            ElapsedTimer displayListTimer;
            DisplayList *dlStart = reinterpret_cast<DisplayList *>(&memory[dlStartAddress]);
            DisplayList *dlEnd = (dlEndAddress > 0) ? reinterpret_cast<RT64::DisplayList *>(&memory[dlEndAddress]) : nullptr;

#       if SCRIPT_ENABLED
            if (currentScript != nullptr) {
                currentScript->processDisplayLists(reinterpret_cast<uint64_t *>(dlStart), reinterpret_cast<uint64_t *>(dlEnd));
            }
#       endif

            if (isHLE) {
                interpreter->processDisplayLists(dlStartAddress, dlStart);
            }
            else {
                interpreter->processRDPLists(dlStartAddress, dlStart, dlEnd);
            }
        }

        if (isHLE) {
            state->spInterrupt();
        }

        // Save the configuration if the state has changed it and the renderer has validated it.
        bool saveValidConfig = false;
        if (state->configurationSaveQueued) {
            std::scoped_lock configurationLock(sharedQueueResources->configurationMutex);
            saveValidConfig = sharedQueueResources->newConfigValidated;
        }

        if (saveValidConfig) {
            saveConfiguration();
            state->configurationSaveQueued = false;
        }
    }

    void Application::updateScreen() {
        appWindow->sdlCheckFilterInstallation();
        screenApiProfiler.logAndRestart();
        state->updateScreen(core.decodeVI(), false);
    }

    void Application::destroyShaderCache() {
        workloadQueue->waitForWorkloadId(state->workloadId);
        presentQueue->waitForPresentId(state->presentId);
        workloadQueue->waitForIdle();
        presentQueue->waitForIdle();
        rasterShaderCache->waitForAll();
        rasterShaderCache->destroyAll();
    }

    // Render targets are keyed by RDRAM address and kept for the session, so every screen drawn so far holds its targets (3.5 GB at MSAA 8X by a mission). Frees them through RT64's resolution-change discard; each is rebuilt on its next draw.
    void Application::releaseRenderTargets() {
        sharedQueueResources->discardFramebuffers();
    }

    void Application::updateMultisampling() {
#   if SAMPLE_LOCATIONS_REQUIRED
        // This operation does nothing if sample locations isn't supported.
        if (!device->getCapabilities().sampleLocations) {
            return;
        }
#   endif

        // Pipelines bake in the sample count, so a new MSAA mode rebuilds every multisampled pipeline and the shader cache.
        std::fprintf(stderr, "[rt64] MSAA now %ux: rebuilding the multisampled pipelines and the shader cache\n", userConfig.msaaSampleCount());

        // Destroy shader cache by waiting for the queues to be idle.
        destroyShaderCache();

        // Recreate the multisampling shaders on the shader library.
        const RenderMultisampling multisampling = RasterShader::generateMultisamplingPattern(userConfig.msaaSampleCount(), device->getCapabilities().sampleLocations);
        shaderLibrary->setupMultisamplingShaders(renderInterface.get(), device.get(), multisampling);

        // Set up shader cache again with new ubershaders.
        rasterShaderCache->setup(device.get(), renderInterface->getCapabilities().shaderFormat, shaderLibrary.get(), multisampling, textureSlots, skipUbershader, appConfig.shaderComboList);

        // Destroy the render target managers for both the state and the queues and configure them with the new multisampling.
        // This also implies the destruction of the contents of the framebuffer managers too.
        sharedQueueResources->updateMultisampling(multisampling);
        workloadQueue->updateMultisampling();
        state->updateMultisampling();

        // Wait for all pipelines of the ubershader to be ready again.
        rasterShaderCache->shaderUber->waitForPipelineCreation();
    }

#ifdef _WIN32
    bool Application::windowMessageFilter(unsigned int message, WPARAM wParam, LPARAM lParam) {
        if (userConfig.developerMode && (presentQueue != nullptr) && (state != nullptr) && !FileDialog::isOpen) {
            const std::lock_guard lock(presentQueue->inspectorMutex);
            if ((presentQueue->inspector != nullptr) && presentQueue->inspector->handleMessage(message, wParam, lParam)) {
                return true;
            }
        }

        switch (message) {
        case WM_KEYDOWN: {
            switch (wParam) {
            case VK_F1:
                processDeveloperShortcut(DeveloperShortcut::Inspector);
                return true;
            case VK_F2:
                processDeveloperShortcut(DeveloperShortcut::RayTracing);
                return true;
            case VK_F3:
                processDeveloperShortcut(DeveloperShortcut::ViewRDRAM);
                return true;
            case VK_F4:
                processDeveloperShortcut(DeveloperShortcut::Replacements);
                return true;
            default:
                // Unknown shortcut.
                break;
            }
        }
        };

        return false;
    }
#endif

    bool Application::sdlEventFilter(SDL_Event *event) {
        // Forward events to ImGui when the inspector is up for developer mode OR
        // when a host ImGui hook is registered (the game-facing controls UI runs
        // without developer mode).
        if ((userConfig.developerMode || GetRenderHookImgui() != nullptr) && (presentQueue != nullptr) && (state != nullptr) && !FileDialog::isOpen) {
            if (queueInspectorEvent(*event)) {
                return true;
            }
        }

        const int shortcut = (event->type == SDL_KEYDOWN) ? rs64_dev_shortcut(event->key.keysym.scancode) : -1;

        if (shortcut >= 0) {
            processDeveloperShortcut((DeveloperShortcut)shortcut);
            return true;
        }

        return false;
    }

    // SDL can hold its joystick lock here and the inspector's frame can call SDL joystick functions, so waiting on inspectorMutex would deadlock.
    bool Application::queueInspectorEvent(const SDL_Event &event) {
        constexpr size_t MaxEvents = 4096;
        bool captured = false;

        switch (event.type) {
        case SDL_MOUSEMOTION:
        case SDL_MOUSEBUTTONDOWN:
        case SDL_MOUSEBUTTONUP:
        case SDL_MOUSEWHEEL:
            captured = inspectorWantsMouse;
            break;
        case SDL_KEYDOWN:
        case SDL_KEYUP:
            captured = inspectorWantsKeyboard;
            break;
        case SDL_TEXTINPUT:
        case SDL_WINDOWEVENT:
            break;
        default:
            return false;
        }

        const std::lock_guard lock(inspectorEventsMutex);
        if ((event.type == SDL_MOUSEMOTION) && !inspectorEvents.empty() && (inspectorEvents.back().type == SDL_MOUSEMOTION)) {
            inspectorEvents.back() = event;
        }
        else if (inspectorEvents.size() < MaxEvents) {
            inspectorEvents.push_back(event);
        }

        return captured;
    }

    std::vector<SDL_Event> Application::takeInspectorEvents() {
        const std::lock_guard lock(inspectorEventsMutex);
        return std::exchange(inspectorEvents, {});
    }

    bool Application::usesWindowMessageFilter() {
        return userConfig.developerMode || (GetRenderHookImgui() != nullptr);
    }

    void Application::ensureHostInspector() {
        // Create the inspector (ImGui context + backend) so a registered host ImGui hook has a frame to draw into, with or without the F1 developer UI.
        if (GetRenderHookImgui() == nullptr) {
            return;
        }

        if (presentQueue == nullptr) {
            return;
        }
        const std::lock_guard lock(presentQueue->inspectorMutex);
        if (presentQueue->inspector == nullptr) {
            presentQueue->inspector = std::make_unique<Inspector>(device.get(), swapChain.get(), chosenGraphicsAPI, appWindow->sdlWindow);
            if (!userPaths.isEmpty()) {
                presentQueue->inspector->setIniPath(userPaths.imguiPath);
            }
        }
    }

    void Application::processDeveloperShortcut(DeveloperShortcut developerShortcut) {
        switch (developerShortcut) {
        case DeveloperShortcut::Inspector: {
            if (userConfig.developerMode) {
                const std::lock_guard lock(presentQueue->inspectorMutex);
                if (!inspectorVisible) {
                    if (presentQueue->inspector == nullptr) {
                        presentQueue->inspector = std::make_unique<Inspector>(device.get(), swapChain.get(), chosenGraphicsAPI, appWindow->sdlWindow);
                        if (!userPaths.isEmpty()) {
                            presentQueue->inspector->setIniPath(userPaths.imguiPath);
                        }
                    }

                    inspectorVisible = true;
                    freeCamClearQueued = true;
                }
                else {
                    inspectorVisible = false;
                    if (GetRenderHookImgui() == nullptr) {
                        presentQueue->inspector.reset(nullptr);
                        inspectorWantsMouse = false;
                        inspectorWantsKeyboard = false;
                    }
                }
            }
            else {
                fprintf(stdout, "Inspector is not available: developer mode is not enabled in the configuration.\n");
            }

            break;
        }
        case DeveloperShortcut::RayTracing: {
            workloadQueue->rtEnabled = !workloadQueue->rtEnabled;
            break;
        }
        case DeveloperShortcut::ViewRDRAM: {
            presentQueue->viewRDRAM = !presentQueue->viewRDRAM;
            break;
        }
        case DeveloperShortcut::Replacements: {
            textureCache->textureMap.replacementMapEnabled = !textureCache->textureMap.replacementMapEnabled;
            break;
        }
        default:
            break;
        };
    }

    void Application::end() {
#   if SCRIPT_ENABLED
        if (currentScript != nullptr) {
            currentScript->finalize();
        }
#   endif

        state.reset();
        workloadQueue.reset();
        presentQueue.reset();

        // Call the deinit hook if one was attached.
        RenderHookDeinit *deinitHook = GetRenderHookDeinit();
        if (deinitHook != nullptr) {
            deinitHook();
        }

        drawDataUploader.reset();
        transformsUploader.reset();
        tilesUploader.reset();
        workloadExtrasUploader.reset();
        workloadVelocityUploader.reset();
        workloadTilesUploader.reset();
        sharedQueueResources.reset();
        rasterShaderCache.reset();
#   if RT_ENABLED
        rtShaderCache.reset();
        blueNoiseTexture.texture.reset();
#   endif
        textureCache.reset();
        framebufferGraphicsWorker.reset();
        textureDirectWorker.reset();
        textureCopyWorker.reset();
        swapChain.reset();
        workloadGraphicsWorker.reset();
        presentGraphicsWorker.reset();
        shaderLibrary.reset();
        vramBallast.clear();
        device.reset();
        renderInterface.reset();

        FileDialog::finish();
    }

    bool Application::loadConfiguration() {
        if (!appConfig.useConfigurationFile || userPaths.isEmpty()) {
            return false;
        }

        std::ifstream cfgStream(userPaths.configurationPath, std::ios_base::in);
        if (!cfgStream.is_open()) {
            return false;
        }

        bool readConfig = ConfigurationJSON::read(userConfig, cfgStream);
        userConfig.validate();
        return readConfig;
    }

    bool Application::saveConfiguration() {
        if (!appConfig.useConfigurationFile || userPaths.isEmpty() || !checkDirectoryCreated(userPaths.dataPath)) {
            return false;
        }

        std::ofstream cfgStream(userPaths.configurationPath, std::ios_base::out);
        if (!cfgStream.is_open()) {
            return false;
        }

        return ConfigurationJSON::write(userConfig, cfgStream);
    }

    bool Application::checkDirectoryCreated(const std::filesystem::path &path) {
        std::filesystem::path dirPath(path);
        return std::filesystem::is_directory(dirPath) || std::filesystem::create_directories(dirPath);
    }

    void Application::updateUserConfig(bool discardFBs) {
        sharedQueueResources->setUserConfig(userConfig, discardFBs);
    }

    void Application::updateEmulatorConfig() {
        sharedQueueResources->setEmulatorConfig(emulatorConfig);
    }

    void Application::updateEnhancementConfig() {
        sharedQueueResources->setEnhancementConfig(enhancementConfig);
    }

    void Application::setFullScreen(bool fullscreen) {
        appWindow->setFullScreen(fullscreen);
    }
};
