//
// RT64
//

#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>

#include "rt64_sampler_library.h"

namespace RT64 {
    // Android swap chains offer RGBA8 but not BGRA8.
#if defined(__ANDROID__)
    static const RenderFormat SwapChainFormat = RenderFormat::R8G8B8A8_UNORM;
#else
    static const RenderFormat SwapChainFormat = RenderFormat::B8G8R8A8_UNORM;
#endif

    struct ShaderRecord {
        std::unique_ptr<RenderPipeline> pipeline;
        std::unique_ptr<RenderPipelineLayout> pipelineLayout;
    };

    // What the ray-traced passes' pipelines are built from.
    struct RS64TracedInputs {
        RenderDevice *device = nullptr;
        RenderShaderFormat shaderFormat = RenderShaderFormat::UNKNOWN;
        RenderMultisampling multisampling;
        bool usesHDR = false;
        const SamplerLibrary *samplerLibrary = nullptr;
        const RenderShader *fullScreenVertexShader = nullptr;

        std::unique_ptr<RenderPipelineLayout> createLayout() const;
        RenderGraphicsPipelineDesc createPassDesc() const;
    };

    struct RS64TracedLights {
        ShaderRecord rs64LightsShadowed;
        ShaderRecord rs64LightsShadowedHalf;
        ShaderRecord rs64LightsShadowedDebug;

        void build(const RS64TracedInputs &inputs);
    };

    struct RS64TracedFog {
        ShaderRecord rs64FogShafts;
        ShaderRecord rs64FogShaftsDebug;
        ShaderRecord rs64HazeShafts;
        ShaderRecord rs64HazeUpsample;

        void build(const RS64TracedInputs &inputs);
    };

    struct RS64TracedShadows {
        ShaderRecord rs64Shadows;
        ShaderRecord rs64ShadowsDebug;
        ShaderRecord rs64ShadowsSoft;
        ShaderRecord rs64ShadowBlurH;
        ShaderRecord rs64ShadowBlurV;
        ShaderRecord rs64ShadowBlurVDebug;
        ShaderRecord rs64ShadowBlurWater;
        ShaderRecord rs64ShadowBlurSun;
        ShaderRecord rs64ShadowTemporal;
        ShaderRecord rs64WaterMirror;
        ShaderRecord rs64WaterMirrorNeg;

        void build(const RS64TracedInputs &inputs);
    };

    struct ShaderLibrary;

    // Builds the ray-traced pipelines on their own thread, only once ray tracing is on: Intel's Linux driver takes over 10 minutes on the soft shadow shader (issue #87).
    struct RS64TracedBuild {
        std::atomic<bool> lightsReady = false;
        std::atomic<bool> fogReady = false;
        std::atomic<bool> shadowsReady = false;

        RS64TracedBuild(ShaderLibrary &library);
        ~RS64TracedBuild();

        // Drops the pipelines and any build in progress, which finishes its current one unseen. Nothing may be drawing with them.
        void reset(const RS64TracedInputs &inputs);

        void start();

        // Starts the build if needed. The first call waits briefly, so drivers that compile quickly show the passes at once.
        void request();

        bool busy();

    private:
        ShaderLibrary &library;
        RS64TracedInputs inputs;
        std::mutex mutex;
        std::condition_variable finishedCondition;
        std::thread thread;
        uint32_t generation = 0;
        bool started = false;
        bool finished = false;
        std::atomic<bool> waited = false;

        void startLocked();
        void run(RS64TracedInputs inputs, uint32_t buildGeneration);
    };

    struct ShaderLibrary : RS64TracedLights, RS64TracedFog, RS64TracedShadows {
        SamplerLibrary samplerLibrary;
        bool usesHDR = false;
        bool usesHardwareResolve = false;
        // Set before setupMultisamplingShaders: draws bind 8 texture slots instead of the bindless texture cache.
        bool textureSlots = false;

        // All shaders.
        ShaderRecord bicubicScaling;
        ShaderRecord boxFilter;
        ShaderRecord compose;
        ShaderRecord debug;
        ShaderRecord fbChangesClear;
        ShaderRecord fbChangesDrawColor;
        ShaderRecord rs64Lights;
        ShaderRecord rs64LightsHalf;
        ShaderRecord rs64LightsUpsample;
        // [0] writes the SDR swap chain (debug views without HDR output), [1] the scRGB one.
        ShaderRecord rs64HdrEncode[3];
        ShaderRecord rs64DepthResolve;
        ShaderRecord rs64DepthCopy;
        ShaderRecord rs64Terrain;
        ShaderRecord rs64TerrainWater;
        ShaderRecord rs64TerrainPacks;
        ShaderRecord rs64TerrainWaterPacks;
        ShaderRecord rs64VrHands;
        ShaderRecord rs64VrHandsMesh;
        ShaderRecord rs64LightsDebug;
        ShaderRecord fbChangesDrawDepth;
        ShaderRecord fbReadAnyChanges;
        ShaderRecord fbReadAnyFull;
        ShaderRecord fbReinterpret;
        ShaderRecord fbWriteColor;
        ShaderRecord fbWriteDepth;
        ShaderRecord fbWriteDepthMS;
        ShaderRecord gaussianFilterRGB3x3;
        ShaderRecord histogramAverage;
        ShaderRecord histogramClear;
        ShaderRecord histogramSet;
        ShaderRecord idle;
        ShaderRecord im3dLine;
        ShaderRecord im3dPoint;
        ShaderRecord im3dTriangle;
        ShaderRecord luminanceHistogram;
        ShaderRecord postProcess;
        ShaderRecord rspModify;
        ShaderRecord rspProcess;
        ShaderRecord rspSmoothNormal;
        ShaderRecord rspVertexTestZ;
        ShaderRecord rspVertexTestZMS;
        ShaderRecord rspWorld;
        ShaderRecord rtCopyColorToDepth;
        ShaderRecord rtCopyDepthToColor;
        ShaderRecord rtCopyColorToDepthMS;
        ShaderRecord rtCopyDepthToColorMS;
        ShaderRecord textureDecode;
        ShaderRecord textureCopy;
        ShaderRecord textureResolve;
        ShaderRecord videoInterfaceLinear;
        ShaderRecord videoInterfaceNearest;
        ShaderRecord videoInterfacePixel;
        ShaderRecord fxaa;

        std::unique_ptr<RS64TracedBuild> rs64Traced;

        ShaderLibrary(bool usesHDR, bool usesHardwareResolve);
        ~ShaderLibrary();
        void setupCommonShaders(RenderInterface *rhi, RenderDevice *device);
        void setupMultisamplingShaders(RenderInterface *rhi, RenderDevice *device, const RenderMultisampling &multisampling);
        void setupRS64Shaders(RenderDevice *device, const RenderMultisampling &multisampling, RenderShaderFormat shaderFormat, const RenderShader *fullScreenVertexShader);
    };
};
