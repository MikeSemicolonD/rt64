//
// RT64
//

#pragma once

#include "common/rt64_profiling_timer.h"
#include "gui/rt64_inspector.h"
#include "render/rt64_vi_renderer.h"

#include "rt64_application_window.h"
#include "rt64_present.h"
#include "rt64_shared_queue_resources.h"

#define PRESENT_QUEUE_SIZE 4

namespace RT64 {
    struct WorkloadQueue;

    struct PresentQueue {
        struct External {
            ApplicationWindow *appWindow = nullptr;
            RenderDevice *device = nullptr;
            RenderSwapChain *swapChain = nullptr;
            RenderWorker *presentGraphicsWorker = nullptr;
            WorkloadQueue *workloadQueue = nullptr;
            SharedQueueResources *sharedResources = nullptr;
            const ShaderLibrary *shaderLibrary = nullptr;
            UserConfiguration::GraphicsAPI createdGraphicsAPI = UserConfiguration::GraphicsAPI::OptionCount;
        };

        External ext;
        std::array<Present, PRESENT_QUEUE_SIZE> presents;
        int threadCursor;
        int writeCursor;
        int barrierCursor;
        std::mutex cursorMutex;
        std::condition_variable cursorCondition;
        uint64_t presentId;
        std::mutex presentIdMutex;
        std::condition_variable presentIdCondition;
        std::thread *presentThread = nullptr;
        std::mutex threadMutex;
        std::atomic<bool> presentThreadRunning = false;
        std::recursive_mutex inspectorMutex;
        std::mutex screenFbChangePoolMutex;
        Framebuffer scratchFb;
        FramebufferChangePool scratchFbChangePool;
        FramebufferChangePool screenFbChangePool;
        std::atomic<bool> viewRDRAM = false;
        std::vector<std::unique_ptr<RenderFramebuffer>> swapChainFramebuffers;

        // FXAA: the VI pass draws into this window-sized texture, then FXAA writes the swap chain.
        std::unique_ptr<RenderTexture> fxaaTexture;
        std::unique_ptr<RenderFramebuffer> fxaaFramebuffer;
        std::unique_ptr<VideoInterfaceDescriptorSet> fxaaDescriptorSet;
        uint32_t fxaaWidth = 0;
        uint32_t fxaaHeight = 0;
        // HDR output and the HDR debug views: the VI pass (or FXAA) draws the SDR game layer, ImGui the overlay layer, then RS64HdrEncodePS writes the swap chain.
        std::unique_ptr<RenderTexture> hdrGameTexture;
        std::unique_ptr<RenderFramebuffer> hdrGameFramebuffer;
        std::unique_ptr<RenderTexture> hdrOverlayTexture;
        std::unique_ptr<RenderFramebuffer> hdrOverlayFramebuffer;
        std::unique_ptr<RenderTexture> hdrEmissiveTexture;
        std::unique_ptr<RenderFramebuffer> hdrEmissiveFramebuffer;
        std::unique_ptr<RS64HdrEncodeDescriptorSet> hdrDescriptorSet;
        uint32_t hdrWidth = 0;
        uint32_t hdrHeight = 0;
        // VR: the 2D screen drawn by the VI pass, then copied raw into the virtual screen's image.
        std::unique_ptr<RenderTexture> vrScreenTexture;
        std::unique_ptr<RenderFramebuffer> vrScreenFramebuffer;
        uint32_t vrScreenWidth = 0;
        uint32_t vrScreenHeight = 0;
        std::unique_ptr<RenderCommandSemaphore> acquiredSemaphore;
        std::vector<std::unique_ptr<RenderCommandSemaphore>> drawSemaphores;
        std::unique_ptr<VIRenderer> viRenderer;
        std::unique_ptr<VIRenderer> emissiveViRenderer;
        std::unique_ptr<Inspector> inspector;
        ProfilingTimer presentProfiler = ProfilingTimer(120);
        Timestamp presentTimestamp;
        // Milliseconds between presents since the last takeFrameTimes, for the periodic frame-time log.
        std::mutex frameTimesMutex;
        std::vector<float> frameTimesMs;
        VIHistory viHistory;
        bool presentWaitEnabled = false;
        std::atomic<bool> surfaceSuspended = false;
        bool surfaceRestored = false;

        // Android lifecycle: stop touching the swap chain before the OS destroys the window (waits out a present in
        // progress), and move it to the new window when the app returns.
        void suspendSurface();
        void resumeSurface(RenderWindow renderWindow);
        void takeFrameTimes(std::vector<float> &out);

        PresentQueue();
        ~PresentQueue();
        void reset();
        void advanceToNextPresent();
        void repeatLastPresent();
        uint32_t previousWriteCursor() const;
        void waitForIdle();
        void waitForPresentId(uint64_t waitId);
        void setup(const External &ext);
        void threadPresent(const Present &present, bool &swapChainValid);
        // VR, inside a headset frame: draws the frame with the VI pass into the virtual screen's image and ends the frame with it. False = no image.
        bool rs64SubmitScreen(RenderTarget *colorTarget, const VI &vi, UserConfiguration::Filtering filtering, bool removeBlackBorders);
        Framebuffer *rs64FollowDraw(Framebuffer *viFb, uint32_t viAddr);
        bool rs64TransitionBlack(const Present &present, const Framebuffer *viFb);
        void rs64VrSubmitFrame(const Present &present, RenderTarget *colorTarget, const InterpolatedFrameCounters &frameCounters, int32_t frame, UserConfiguration::Filtering filtering, bool removeBlackBorders);
        void skipInterpolation();
        void notifyPresentId(const Present &present);
        void threadAdvanceBarrier();
        void threadLoop();
    };
};