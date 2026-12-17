//
// RT64
//

#pragma once

#include <atomic>
#include <mutex>

#include "common/rt64_common.h"
#include "common/rt64_emulator_configuration.h"
#include "common/rt64_enhancement_configuration.h"
#include "render/rt64_descriptor_sets.h"
#include "render/rt64_render_target_manager.h"

#include "rt64_framebuffer_manager.h"
#include "rt64_rs64_vr.h"

#if RT_ENABLED
#   include "render/rt64_raytracing_resources.h"
#endif

namespace RT64 {
    // VR: one eye's scene depth (R32F, sample 0) from a rendered frame, with the game projection terms the controller pass rebuilds that depth with.
    struct RS64VrDepthEye {
        std::unique_ptr<RenderTexture> texture;
        std::unique_ptr<RenderFramebuffer> framebuffer;
        std::unique_ptr<RenderTargetCopyDescriptorSet> input;
        uint32_t width = 0;
        uint32_t height = 0;
        bool valid = false;
        float zColumn[4] = {};
        float wColumn[4] = {};
        float depthScale = 0.0f;
        float depthOffset = 0.0f;
    };

    struct RS64VrDepthSlot {
        RS64VrDepthEye eyes[2];
        rs64vr::EyeViews views;
        float unitsPerMeter = 0.0f;
    };

    struct InterpolatedFrameCounters {
        uint32_t presented = 0;
        uint32_t available = 0;
        uint32_t count = 0;
        bool skipped = false;

        // The workload's MSAA mode, as the present of that workload can run after a switch.
        bool msaa = false;
        // VR: every rendered frame, the first too, has its own target and eye views, so the present side always pairs a left and right eye of one pose.
        bool vr = false;
        // VR: a 2D screen for the virtual screen, rendered once with no eyes.
        bool vrScreen = false;
    };

    struct SharedQueueResources {
        // Render configuration.
        uint32_t swapChainWidth = 0;
        uint32_t swapChainHeight = 0;
        uint32_t swapChainRate = 0;
        hlslpp::float2 resolutionScale = 1.0f;
        // The resolution multiplier before SSAA, so the host menu offers only the SSAA steps the cap allows (rs64CappedSsaa).
        std::atomic<float> ssaaBaseScale{ 1.0f };
        uint32_t targetRate = 0;
        UserConfiguration userConfig;
        EnhancementConfiguration enhancementConfig;
        EmulatorConfiguration emulatorConfig;
        bool swapChainSizeChanged = false;
        bool rtConfigChanged = true;
        bool userConfigChanged = true;
        bool fbConfigChanged = true;
        bool releaseTargets = false;
        bool newConfigValidated = false;
        std::mutex configurationMutex;

        // Render resource managers.
        FramebufferManager framebufferManager;
        RenderTargetManager renderTargetManager;
        std::mutex managerMutex;

        // Workload to present state.
        uint32_t viOriginalRate = 0;
        std::vector<uint32_t> colorImageAddressVector;
        std::unordered_set<uint32_t> colorImageAddressSet;
        std::atomic<uint64_t> colorImageWorkloadId{ 0 };
        std::vector<std::unique_ptr<RenderTarget>> interpolatedColorTargets;

        // VR: the right eye of each rendered frame and the eye poses both eyes used, indexed like interpolatedColorTargets so its present wait guards them too.
        std::vector<std::unique_ptr<RenderTarget>> vrRightTargets;
        std::vector<rs64vr::EyeViews> vrTargetViews;

        // VR: three depth slots, so the workload always fills one that is neither the last published nor the one the controller pass is reading.
        RS64VrDepthSlot vrDepth[3];
        std::mutex vrDepthMutex;
        int vrDepthPublished = -1;
        int vrDepthReading = -1;
        InterpolatedFrameCounters interpolatedFrames[2];
        uint32_t interpolatedFramesIndex = 0;
        std::mutex interpolatedMutex;
        std::condition_variable interpolatedCondition;
        std::mutex workloadMutex;

        void setSwapChainSize(uint32_t width, uint32_t height) {
            std::scoped_lock<std::mutex> configurationLock(configurationMutex);
            if ((swapChainWidth != width) || (swapChainHeight != height)) {
                swapChainWidth = width;
                swapChainHeight = height;
                swapChainSizeChanged = true;
            }
        }

        void setSwapChainRate(uint32_t rate) {
            std::scoped_lock<std::mutex> configurationLock(configurationMutex);
            swapChainRate = rate;
        }

        void setUserConfig(const UserConfiguration &newUserConfig, bool discardFBs) {
            std::scoped_lock<std::mutex> configurationLock(configurationMutex);
            userConfig = newUserConfig;
            userConfigChanged = true;
            fbConfigChanged = discardFBs;
            newConfigValidated = false;
        }

        void setEmulatorConfig(const EmulatorConfiguration &newEmulatorConfig) {
            std::scoped_lock<std::mutex> configurationLock(configurationMutex);
            emulatorConfig = newEmulatorConfig;
        }

        void setEnhancementConfig(const EnhancementConfiguration &newEnhancementConfig) {
            std::scoped_lock<std::mutex> configurationLock(configurationMutex);
            enhancementConfig = newEnhancementConfig;
        }

        void updateMultisampling(const RenderMultisampling &multisampling) {
            interpolatedFrames[0].skipped = true;
            interpolatedFrames[1].skipped = true;
            renderTargetManager.destroyAll();
            renderTargetManager.setMultisampling(multisampling);
        }

        // The workload thread frees the render targets, tile copies and interpolated targets once the last frame's interpolated frames are shown, as on a resolution change.
        void discardFramebuffers() {
            std::scoped_lock<std::mutex> configurationLock(configurationMutex);
            releaseTargets = true;
        }

#   if RT_ENABLED
        RaytracingConfiguration rtConfig;

        void setRtConfig(const RaytracingConfiguration &newRtConfig) {
            std::scoped_lock<std::mutex> configurationLock(configurationMutex);
            rtConfig = newRtConfig;
            rtConfigChanged = true;
        }
#   endif
    };
};