//
// RT64
//

#pragma once

#include <array>

#include <stdint.h>

#include "common/rt64_emulator_configuration.h"
#include "common/rt64_user_configuration.h"
#include "hle/rt64_framebuffer_manager.h"
#include "hle/rt64_workload.h"
#include "preset/rt64_preset_scene.h"
#include "shared/rt64_frame_params.h"
#include "shared/rt64_gpu_tile.h"
#include "shared/rt64_render_indices.h"
#include "shared/rt64_rs64_shadow_blur_cb.h"
#include "shared/rt64_render_params.h"
#include "shared/rt64_rs64_terrain_cb.h"

#include "rt64_buffer_uploader.h"
#include "rt64_descriptor_sets.h"
#include "rt64_framebuffer_renderer_call.h"
#include "rt64_raster_shader_cache.h"
#include "rt64_render_target.h"
#include "rt64_rsp_processor.h"
#include "rt64_vertex_processor.h"

#if RT_ENABLED
#   include "rt64_raytracing_resources.h"
#   include "rt64_raytracing_shader_cache.h"
#endif

namespace RT64 {
    struct DynamicTextureView {
        const RenderTexture *texture = nullptr;
        uint32_t dstIndex = 0;
        const RenderTextureView *textureView = nullptr;
    };

    struct RasterScene {
        std::vector<uint32_t> instanceIndices;

        RasterScene();
    };

    struct RenderTargetDrawCall {
        typedef std::pair<uint32_t, bool> SceneIndexPair;

        RenderFramebufferStorage *fbStorage = nullptr;
        std::vector<RasterScene> rasterScenes;
        std::vector<SceneIndexPair> sceneIndices;
        int32_t rs64LightsAfterScene = -1;
        // The horizon mirror runs after this scene (the view's last), once its effect sprites and late craft are drawn.
        int32_t rs64MirrorAfterScene = -1;
#   if RT_ENABLED
        std::vector<RaytracingScene> rtScenes;
#   endif
    };

    struct RSPSmoothNormalGenerationCB {
        uint32_t indexStart;
        uint32_t indexCount;
    };

    struct FramebufferRenderer {
        std::vector<uint32_t> textureCacheVersions;
        std::vector<Texture *> textureCacheTextures;
        std::vector<Texture *> textureCacheTextureReplacements;
        std::vector<uint32_t> textureCacheFreeSpaces;
        uint32_t textureCacheSize = 0;
        uint32_t textureCacheGlobalVersion = 0;
        bool textureCacheReplacementMapEnabled = false;
        std::vector<InstanceDrawCall> instanceDrawCallVector;
        std::vector<RenderPipelineProgram> hitGroupVector;
        std::vector<interop::RenderIndices> renderIndicesVector;
        // Per-vertex renderIndex (draw-coalescing): one entry per global vertex,
        // = the renderIndex of the object owning that vertex. Uploaded as vertex
        // stream 3 so a merged draw can span multiple objects. See s_ri_collisions.
        std::vector<uint32_t> renderIndexData;      // indexed-triangle vertices
        std::vector<uint32_t> rawRenderIndexData;   // raw/rect vertices
        std::vector<DynamicTextureView> dynamicTextureViewVector;
        std::vector<RenderTextureBarrier> dynamicTextureBarrierVector;
        std::unique_ptr<BufferUploader> shaderUploader;
        std::vector<RSPSmoothNormalGenerationCB> rspSmoothNormalVector;
        std::array<RenderInputSlot, 4> vertexInputSlots;
        std::array<RenderVertexBufferView, 4> indexedVertexViews;
        std::array<RenderVertexBufferView, 4> rawVertexViews;
        RenderIndexBufferView indexBufferView;
        RenderBuffer *testZIndexBuffer = nullptr;
        RenderIndexBufferView testZIndexBufferView;
        BufferPair renderIndicesBuffer;
        BufferPair renderIndexBuffer;       // upload of renderIndexData (vertex stream 3, indexed)
        BufferPair rawRenderIndexBuffer;    // upload of rawRenderIndexData (vertex stream 3, raw)
        BufferPair interleavedRastersBuffer;
        uint32_t interleavedRastersCount = 0;
        BufferPair frameParamsBuffer;
        RenderPipelineLayout *rendererPipelineLayout = nullptr;

        // RS64 HDR emissive replay: the ubershader's two pipelines (by zCmp) and this recording's frame (see RenderTarget::rs64Emissive).
        const RenderPipeline *rs64EmissivePipelines[2] = {};
        uint64_t rs64EmissiveEpoch = 0;

        RenderPipeline *postBlendDitherNoiseAddPipeline = nullptr;
        RenderPipeline *postBlendDitherNoiseSubPipeline = nullptr;
        RenderPipeline *postBlendDitherNoiseSubNegativePipeline = nullptr;
        std::unique_ptr<FramebufferRendererDescriptorCommonSet> descCommonSet;
        std::unique_ptr<FramebufferRendererDescriptorTextureSet> descTextureSet;

        // D3D11 and small GPUs bind each draw's tiles to 8 fixed slots instead of indexing the bindless cache.
        // Set 1 holds 2D textures and set 2 holds 1D TMEM; each slot's other set gets a dummy of the matching type.
        struct SlotSource {
            const RenderTexture *texture = nullptr;
            const RenderTextureView *view = nullptr;
            bool tmem = false;

            // WebGPU only: the slot's own sampler, since its 16-sampler limit can't hold the 18 shared ones.
            const RenderSampler *sampler = nullptr;

            bool operator==(const SlotSource &other) const {
                return (texture == other.texture) && (view == other.view) && (tmem == other.tmem) && (sampler == other.sampler);
            }
        };

        bool textureSlots = false;
        std::vector<std::unique_ptr<FramebufferRendererDescriptorTextureSet>> slotTextureSetPool;
        uint32_t slotTextureSetCursor = 0;
        std::vector<std::unique_ptr<FramebufferRendererDescriptorTextureSet>> slotTMEMSetPool;
        uint32_t slotTMEMSetCursor = 0;
        uint32_t slotTMEMCount = 8;
        std::array<SlotSource, 8> slotTextureSetSources = {};
        std::vector<SlotSource> slotSources;
        std::vector<uint32_t> slotDynamicIndices;
        std::unique_ptr<RenderTexture> slotDummyTexture;
        std::unique_ptr<RenderTexture> slotDummyTMEM;
        bool slotDummiesTransitioned = false;
        const interop::GPUTile *slotGPUTiles = nullptr;
        const interop::RDPTile *slotRDPTiles = nullptr;
        std::unique_ptr<RenderTexture> dummyColorTarget;
        std::unique_ptr<RenderTexture> dummyDepthTarget;
        std::unique_ptr<RenderTextureView> dummyColorTargetView;
        std::unique_ptr<RenderTextureView> dummyDepthTargetView;
        bool dummyColorTargetTransitioned = false;
        bool dummyDepthTargetTransitioned = false;
        std::vector<uint32_t> descriptorTextureVersions;
        uint32_t descriptorTextureGlobalVersion = 0;
        bool descriptorTextureReplacementMapEnabled = false;
        std::unique_ptr<RSPSmoothNormalDescriptorSet> smoothDescSet;
        std::unique_ptr<RSPVertexTestZDescriptorSet> vertexTestZSet;
        interop::FrameParams frameParams;
        const ShaderLibrary *shaderLibrary = nullptr;

#   if RT_ENABLED
        const RenderTexture *blueNoiseTexture = nullptr;
        const RaytracingState *rtState = nullptr;
        const RenderPipelineLayout *rtPipelineLayout = nullptr;
        std::unique_ptr<RaytracingResources> rtResources;
        bool rtSupport = false;
#   endif

        // One colour target and its framebuffer, rebuilt when the size changes.
        struct RS64Target {
            std::unique_ptr<RenderTexture> texture;
            std::unique_ptr<RenderFramebuffer> framebuffer;
            uint32_t width = 0;
            uint32_t height = 0;

            void ensure(RenderDevice *device, uint32_t w, uint32_t h, RenderFormat format);
        };

        // RS64 passes of one framebuffer pair: their constant buffers, descriptor sets and intermediate targets, and which passes were filled.
        struct RS64FramebufferState {
            std::unique_ptr<RenderBuffer> lightsBuffer;
            std::unique_ptr<RS64LightsDescriptorSet> lightsSet;
            // Point lights at half resolution (ROGUESQ_RT_LIGHTS_HALF): drawn into lightsHalf, then added to the frame by the upsample.
            std::unique_ptr<RS64LightsUpsampleDescriptorSet> lightsUpsampleSet;
            RS64Target lightsHalf;
            bool lightsHalfOn = false;
            // MSAA colour target: the passes read depth from depthCopy (sample 0) and colour from the target's resolve.
            std::unique_ptr<RenderTargetCopyDescriptorSet> depthResolveSet;
            RS64Target depthCopy;
            bool msaa = false;
            // Glowing panel faces: the lights CB in faces-only mode, drawn over the frame (the lights pass itself only tints it).
            std::unique_ptr<RenderBuffer> panelsBuffer;
            std::unique_ptr<RS64LightsDescriptorSet> panelsSet;
            bool panels = false;
            bool lightsDebug = false;
            std::unique_ptr<RenderBuffer> shadowsBuffer;
            std::unique_ptr<RS64TracedDescriptorSet> shadowsSet;
            bool shadowsDebug = false;
            bool lightsOn = false;
            bool shadowsOn = false;
            std::unique_ptr<RS64TracedDescriptorSet> lightsShadowedSet;
            bool lightsShadowed = false;
            const void *target = nullptr;
            // This pair draws a new view over an earlier 3D pair on the same colour target after clearing its depth (the cockpit over the world).
            bool newView = false;
            // Rows the main view draws in (its scissor: a cutscene's letterbox picture); the passes write only there. Empty = the whole viewport.
            int32_t viewTop = 0;
            int32_t viewBottom = 0;
            std::unique_ptr<RenderBuffer> fogBuffer;
            std::unique_ptr<RS64TracedDescriptorSet> fogSet;
            bool fogDebug = false;
            bool fogOn = false;
            bool fogShade = false;
            bool hazeOn = false;
            // Haze at half resolution: traced into hazeHalf (bound as the fog set's gColor), then added to the frame by the upsample.
            RS64Target hazeHalf;
            std::unique_ptr<RenderTexture> softMask;
            std::unique_ptr<RenderTexture> softPing;
            std::unique_ptr<RenderTexture> softIndirect;
            std::unique_ptr<RenderTexture> softIndirectPing;
            std::unique_ptr<RenderFramebuffer> softMaskFb;
            std::unique_ptr<RenderFramebuffer> softPingFb;
            uint32_t softW = 0;
            uint32_t softH = 0;
            bool softHalf = false;
            std::unique_ptr<RS64ShadowBlurDescriptorSet> blurHSet;
            std::unique_ptr<RS64ShadowBlurDescriptorSet> blurVSet;
            std::unique_ptr<RenderBuffer> blurHBuffer;
            std::unique_ptr<RenderBuffer> blurVBuffer;
            bool shadowsSoft = false;
            // Horizon mirror: the trace's third target (where missed water rays found their sky, weight, sky colour) and the colour target after the view's last draw.
            std::unique_ptr<RenderTexture> softMirror;
            std::unique_ptr<RenderTexture> mirrorLate;
            std::unique_ptr<RS64WaterMirrorDescriptorSet> mirrorSet;
            bool mirrorOn = false;
            uint32_t mirrorW = 0;
            uint32_t mirrorH = 0;
            RenderFormat mirrorFormat = RenderFormat::UNKNOWN;
            // Temporal AO / indirect history (mask + indirect), two sets alternating: the pass writes histWrite and reads the other.
            std::unique_ptr<RenderTexture> histMask[2];
            std::unique_ptr<RenderTexture> histIndirect[2];
            std::unique_ptr<RenderFramebuffer> histFb[2];
            std::unique_ptr<RS64ShadowTemporalDescriptorSet> temporalSet;
            uint32_t histWrite = 0;
            bool temporalOn = false;
            // Interpolated frame reusing the real frame's trace: the temporal pass reprojects history histWrite into the other set, which stays the spare.
            bool reuseTrace = false;
            uint32_t histTarget = 0;
            // The previous frame of this slot: its main view's objects by matrix id, screen-from-view and viewport (history is reprojected through them).
            std::unordered_map<uint32_t, rs64lights::Mat4> prevObjects;
            rs64lights::Mat4 prevScreenFromView = {};
            float prevViewport[4] = {};
            bool histValid = false;

            void create(RenderDevice *device);
        };

        struct Framebuffer {
            std::unique_ptr<RenderBuffer> paramsBuffer;
            std::unique_ptr<FramebufferRendererDescriptorFramebufferSet> descRealFbSet;
            std::unique_ptr<FramebufferRendererDescriptorFramebufferSet> descDummyFbSet;
            std::set<RenderTarget *> transitionRenderTargetSet;
            RenderTargetDrawCall renderTargetDrawCall;
            RenderViewport viewport;
            RS64FramebufferState rs64;
        };

        // Per displayed frame: the main view's opaque casters as one mesh over worldPosBuffer (plume's Vulkan BLAS build handles one mesh only).
        struct RS64ShadowScene {
            std::vector<uint32_t> indices;
            std::vector<rs64lights::IndexRange> ranges;
            // Alpha-tested casters: a non-opaque BLAS (TLAS mask 0x04) plus the triangle -> draw table the traced passes sample through.
            std::vector<rs64lights::CutoutRange> cutoutRanges;
            std::vector<uint32_t> cutoutIndices;
            std::vector<rs64lights::CutoutEntry> cutoutTable;
            uint32_t cutoutDrawCount = 0;
            // The world view's main transform, so a later view's pass (the cockpit) keeps the world's cast-only triangles when it regathers.
            uint32_t worldViewTi = UINT32_MAX;
            std::unique_ptr<RenderBuffer> cutoutIndexBuffer, cutoutTableBuffer, cutoutBlasBuffer, cutoutBlasScratch;
            std::unique_ptr<RenderAccelerationStructure> cutoutBlas;
            uint64_t cutoutIndexCapacity = 0, cutoutTableCapacity = 0, cutoutBlasCapacity = 0, cutoutBlasScratchCapacity = 0;
            // GPU-local copies the traced passes read per candidate hit (the upload copies stay for the BLAS build).
            std::unique_ptr<RenderBuffer> cutoutIndexGpu, cutoutTableGpu;
            uint64_t cutoutIndexGpuCapacity = 0, cutoutTableGpuCapacity = 0, cutoutIndexBytes = 0, cutoutTableBytes = 0;
            const RenderBuffer *texCoords = nullptr;
            uint64_t texCoordsSize = 0;
            // RSPProcessCS's shaded vertex colours (float4, fog in alpha): the traced sky dome's shade and haze.
            const RenderBuffer *shadedCols = nullptr;
            uint64_t shadedColsSize = 0;
            const RenderBuffer *worldPos = nullptr;
            uint32_t vertexCount = 0;
            std::unique_ptr<RenderBuffer> indexBuffer, blasBuffer, tlasBuffer, blasScratch, tlasScratch, instancesBuffer;
            uint64_t indexCapacity = 0, blasCapacity = 0, tlasCapacity = 0, blasScratchCapacity = 0, tlasScratchCapacity = 0, instancesCapacity = 0;
            std::unique_ptr<RenderAccelerationStructure> blas, tlas;
            bool ready = false;
            // Static HMP terrain: one BLAS per map version in map space, instanced each frame through the terrain draw's transform.
            std::shared_ptr<const rs64lights::TerrainMap> terrainMap;
            uint64_t terrainBuiltVersion = 0;
            std::unique_ptr<RenderBuffer> terrainPosBuffer, terrainIndexBuffer, terrainBlasBuffer, terrainScratch;
            std::unique_ptr<RenderBuffer> terrainNormalBuffer, terrainIndexGpu, terrainNormalGpu, terrainPosGpu;
            uint64_t terrainIndexBytes = 0, terrainNormalBytes = 0;
            // First water triangle in the terrain mesh (the water quads follow the ground); 0 when the map has none.
            uint32_t terrainWaterPrim = 0;
            // Hit colours of the terrain mesh's cells (header: triangles per ground cell, first water triangle, ground cells; then rgba8 per cell).
            std::unique_ptr<RenderBuffer> terrainColorBuffer, terrainColorGpu;
            uint64_t terrainColorBytes = 0;
            std::unique_ptr<RenderAccelerationStructure> terrainBlas;
            float terrainTransform[3][4] = {};
            bool terrainActive = false;
            uint64_t terrainOriginVersion = 0;
            int32_t terrainOriginX = 0, terrainOriginZ = 0;
            // Hit colours for bounce light and reflections: per opaque caster draw (BLAS triangle order) and per emissive draw (instance 7, mask 0x80, never a shadow caster).
            std::vector<uint32_t> rangeCalls;
            std::vector<rs64lights::IndexRange> emissiveRanges;
            std::vector<uint32_t> emissiveCalls;
            // Per emissive range: 1 when the draw writes no depth (translucent), tagged 252 in its hit colour.
            std::vector<uint8_t> emissiveDepthless;
            // The sky dome's draws this frame and the colours a missed water reflection ray takes from them (horizon, zenith; w = 1 when valid).
            std::vector<rs64lights::IndexRange> skyRanges;
            std::vector<uint32_t> skyCalls;
            hlslpp::float4 skyHorizon = hlslpp::float4(0.0f, 0.0f, 0.0f, 0.0f);
            hlslpp::float4 skyZenith = hlslpp::float4(0.0f, 0.0f, 0.0f, 0.0f);
            // The dome's world transform (camera space) from its first draw this frame, and its sphere in camera space (centre, radius; w = 0 when unknown).
            rs64lights::Mat4 skyWorld = rs64lights::identity();
            bool skyWorldValid = false;
            hlslpp::float4 skyDome = hlslpp::float4(0.0f, 0.0f, 0.0f, 0.0f);
            std::vector<uint32_t> emissiveIndices;
            std::vector<rs64lights::HitColorEntry> hitTable, emissiveTable;
            uint32_t terrainColor = 0;
            uint32_t averageColor = 0;
            std::unique_ptr<RenderBuffer> hitTableBuffer, hitTableGpu, emissiveTableBuffer, emissiveTableGpu;
            uint64_t hitTableCapacity = 0, hitTableGpuCapacity = 0, emissiveTableCapacity = 0, emissiveTableGpuCapacity = 0, hitTableBytes = 0, emissiveTableBytes = 0;
            std::unique_ptr<RenderBuffer> emissiveIndexBuffer, emissiveBlasBuffer, emissiveBlasScratch;
            uint64_t emissiveIndexCapacity = 0, emissiveBlasCapacity = 0, emissiveBlasScratchCapacity = 0;
            std::unique_ptr<RenderAccelerationStructure> emissiveBlas;
            uint32_t hitCount = 0, emissiveCount = 0;
            // Craft draws (instance 8, mask 0x01): their own BLAS, so history snapshots of the opaque BLAS never hold a ship.
            std::vector<rs64lights::IndexRange> craftRanges;
            std::vector<uint32_t> craftIndices;
            std::unique_ptr<RenderBuffer> craftIndexBuffer, craftBlasBuffer, craftBlasScratch;
            uint64_t craftIndexCapacity = 0, craftBlasCapacity = 0, craftBlasScratchCapacity = 0;
            std::unique_ptr<RenderAccelerationStructure> craftBlas;
            // Off-screen casters: past frames' opaque BLASes, placed through the terrain transform (camera_k -> map -> camera_now).
            struct History {
                std::unique_ptr<RenderBuffer> blasBuffer;
                std::unique_ptr<RenderAccelerationStructure> blas;
                float terrainTransform[3][4] = {};
                uint64_t mapVersion = 0;
            };
            History history[4];
            // An evicted slot is still in the TLAS being recorded; freed on the next scene build.
            History retired;
            uint32_t historyNext = 0, historyFrame = 0;
            uint32_t historyMask = 0;
            float historyCam[4][4] = {};
        };

        RS64ShadowScene rs64Shadow;
        rs64lights::FogCache rs64FogCache;
        std::unique_ptr<RenderBuffer> rs64CutoutPlaceholder;

        // RS64 whole-map terrain pass: GPU copies of the map, rebuilt when its version changes, and this workload's anchor call parameters.
        struct RS64TerrainGPU {
            uint64_t version = 0;
            uint32_t layers = 0;
            // Per layer: its texture as the game loads it into TMEM and RT64's hash of that, so texture packs can replace it; the replacement's
            // texture cache index this frame (UINT32_MAX = none, the ROM texels are drawn). The first layersQueued went to the cache (rs64TerrainTextures).
            std::vector<std::array<uint8_t, 4096>> layerTMEM;
            std::vector<uint64_t> layerHash;
            std::vector<uint32_t> layerReplaced;
            size_t layersQueued = 0;
            uint32_t replacementGeneration = 0;
            // Keyed by bank, or 0x10000 | id for an animated id (recordRS64TerrainSetup); kept across runtime edits.
            std::unordered_map<uint32_t, uint32_t> layerOf;
            // This frame's gFrame carries replacement indices (recordRS64Terrain then draws the pack variant).
            bool anyReplaced = false;
            std::unique_ptr<RenderBuffer> staging, heights, colors, cellLayers, texels;
            uint64_t heightsBytes = 0, colorsBytes = 0, cellLayersBytes = 0, texelsBytes = 0;
            // Per frame: lighting, the animated water surface and each layer's current animation frame (RS64TerrainVS gFrame), rewritten in recordSetup.
            std::unique_ptr<RenderBuffer> frame;
            uint32_t frameFloat4s = 0;
            // Animated textures: the cells' layer and the layer of each frame.
            struct Anim {
                uint32_t layer = 0;
                uint32_t fps = 0;
                std::vector<uint32_t> frames;
            };
            std::vector<Anim> anims;
            // Per frame: each chunk's LOD (0xFF culled) then the per-LOD chunk lists (gChunks); lodBase/lodCount index the lists.
            std::unique_ptr<RenderBuffer> chunks;
            uint32_t chunksCapacity = 0;
            static constexpr uint32_t MaxLods = 8;
            uint32_t lodBase[MaxLods] = {}, lodCount[MaxLods] = {};
            // The water draw's visible blocks in gChunks.
            uint32_t waterBase = 0, waterCount = 0;
            // Per chunk: ground height range (record units), for frustum culling.
            std::vector<int32_t> chunkMinH, chunkMaxH;
            std::unique_ptr<RS64TerrainDescriptorSet> set;
        };
        RS64TerrainGPU rs64TerrainGpu;
        std::shared_ptr<const rs64lights::TerrainMap> rs64TerrainMap;
        rs64lights::TerrainPassFrame rs64TerrainFrame;
        interop::RS64TerrainCB rs64TerrainCB = {};
        // The anchor's record space to clip space this frame (world * viewProj, row vectors), for chunk culling and LOD.
        hlslpp::float4x4 rs64TerrainMvp = hlslpp::float4x4(0.0f);

        std::vector<Framebuffer> framebufferVector;
        std::vector<BufferUploader *> pendingUploaders;
        uint32_t framebufferCount = 0;

        struct DrawParams {
            RenderWorker *worker;
            RenderFramebufferStorage *fbStorage;
            const Workload *curWorkload;
            uint32_t fbPairIndex;
            uint32_t fbWidth;
            uint32_t fbHeight;
            uint32_t targetWidth;
            uint32_t targetHeight;
            RasterShaderCache *rasterShaderCache;
            hlslpp::float2 resolutionScale;
            float aspectRatioSource;
            float pixelAspect = 1.0f;
            float aspectRatioTarget;
            float extAspectPercentage;
            float horizontalMisalignment;
            PresetScene presetScene;
            bool rtEnabled;
            uint64_t submissionFrame;
            float deltaTimeMs;
            bool ubershadersOnly;
            bool postBlendNoise;
            bool postBlendNoiseNegative;
            uint32_t maxGameCall;
            bool rs64Lights = false;
        };

        // The RS64 passes of one framebuffer pair: which run, the main 3D view they light and the call after which they split the raster scenes.
        struct RS64Passes {
            bool msaa = false;
            bool newView = false;
            bool lightsWanted = false;
            bool shadowsWanted = false;
            bool fogWanted = false;
            bool lightShadowsWanted = false;
            bool sceneWanted = false;
            bool postWanted = false;
            uint32_t projIndex = UINT32_MAX;
            uint32_t lastIndex = UINT32_MAX;
            uint32_t splitProj = UINT32_MAX;
            uint32_t splitCall = UINT32_MAX;

            // Set while the projections are recorded: the main view's transforms and screen mapping, and where the scenes were split.
            bool sawPersp = false;
            bool split = false;
            bool mirrorSplit = false;
            bool haveProj = false;
            uint32_t transformsIndex = 0;
            hlslpp::float2 screenScale = { 1.0f, 1.0f };
            hlslpp::float2 screenOffset = { 0.0f, 0.0f };
        };

        FramebufferRenderer(RenderWorker *worker, bool rtSupport, UserConfiguration::GraphicsAPI graphicsAPI, const ShaderLibrary *shaderLibrary);
        ~FramebufferRenderer();
        void resetFramebuffers(RenderWorker *worker, bool ubershadersVisible, float ditherNoiseStrength, const RenderMultisampling &multisampling);
        void updateTextureCache(TextureCache *textureCache);
        void createGPUTiles(const DrawCallTile *callTiles, uint32_t callTileCount, interop::GPUTile *dstGPUTiles, const FramebufferManager *fbManager, TextureCache *textureCache, uint64_t submissionFrame);
        uint32_t getDestinationIndex();
        uint32_t getTextureIndex(RenderTarget *renderTarget);
        uint32_t getTextureIndex(const FramebufferManager::TileCopy &tileCopy);
        void updateMultisampling();
        void updateShaderDescriptorSet(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers, bool raytracingEnabled);
        void updateRSPSmoothNormalSet(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers);
        void updateRSPVertexTestZSet(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers);
        void updateShaderViews(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers, bool raytracingEnabled);
        void submitRSPSmoothNormalCompute(RenderWorker *worker, const OutputBuffers *outputBuffers);
        bool submitDepthAccess(RenderWorker *worker, RenderFramebufferStorage *fbStorage, bool readOnly, bool &depthState);
        void submitRasterScene(RenderWorker *worker, const Framebuffer &framebuffer, RenderFramebufferStorage *fbStorage, const RasterScene &rasterScene, bool &depthState);
        void submitRS64Emissive(RenderWorker *worker, const Framebuffer &framebuffer, RenderFramebufferStorage *fbStorage, const RasterScene &rasterScene, RenderDescriptorSet *descRealFbSet, bool &depthState);
        bool rs64BindEmissiveMask(RenderWorker *worker, RenderFramebufferStorage *fbStorage);
        void addFramebuffer(const DrawParams &p);
        void stampRenderIndices(const DrawData &drawData, const InstanceDrawCall &call, uint32_t instanceIndex);
        static float aspectRatioScaleFor(const FixedRect &scissorRect, float pixelAspect, float aspectRatioSource, float aspectRatioTarget);
        static FixedRect targetWriteRect(const FixedRect &rect, const FixedRect &scissorRect, hlslpp::float2 resolutionScale, int32_t fbWidth, float aspectRatioScale);
        RS64Passes planRS64Passes(const DrawParams &p, Framebuffer &framebuffer);
        void finishRS64Passes(const DrawParams &p, Framebuffer &framebuffer, const RS64Passes &passes);
        void fillRS64ScenePasses(const DrawParams &p, Framebuffer &framebuffer, const RS64Passes &passes, bool lightsFilled, bool &shadowsFilled, bool &fogFilled);
        rs64lights::Sun resolveRS64Sun(const DrawParams &p, const RS64Passes &passes, uint32_t mainTi, const std::vector<interop::float4x4> &terrainWorld, const rs64lights::TerrainFrame &tf);
        rs64lights::FogParams pickRS64Fog(const DrawParams &p, uint32_t mainTi);
        void setRS64TerrainAnchor(const DrawParams &p, const GameCall &call, interop::float2 resolution);
        bool fillRS64Lights(const DrawParams &p, Framebuffer &framebuffer, uint32_t transformsIndex, hlslpp::float2 screenScale, hlslpp::float2 screenOffset);
        bool rs64ViewFromScreen(const DrawParams &p, uint32_t transformsIndex, hlslpp::float2 screenScale, hlslpp::float2 screenOffset, rs64lights::Mat4 &out, rs64lights::ScreenMap *mapOut = nullptr);
        bool fillRS64Shadows(const DrawParams &p, Framebuffer &framebuffer, uint32_t transformsIndex, hlslpp::float2 screenScale, hlslpp::float2 screenOffset, const rs64lights::Sun &sun, const rs64lights::FogParams &fog);
        void fillRS64Temporal(const DrawParams &p, Framebuffer &framebuffer, uint32_t transformsIndex, const rs64lights::Mat4 &viewFromScreen, interop::RS64ShadowBlurCB &bcb);
        void recordRS64Shadows(RenderWorker *worker, const Framebuffer &framebuffer, bool &depthState);
        void recordRS64Mirror(RenderWorker *worker, const Framebuffer &framebuffer, bool &depthState);
        void prepareRS64MSAA(const DrawParams &p, Framebuffer &framebuffer);
        void bindRS64Depth(const DrawParams &p, const Framebuffer &framebuffer, RenderDescriptorSetBase &set, uint32_t slot);
        void recordRS64MSAAResolve(RenderWorker *worker, const Framebuffer &framebuffer, bool resolveColor, bool &depthState);
        void ensureRS64SoftTargets(RenderWorker *worker, Framebuffer &framebuffer, uint32_t width, uint32_t height, bool halfTrace);
        void buildRS64HitColors(const DrawParams &p, const std::vector<std::pair<rs64lights::IndexRange, uint32_t>> &terrainCalls, const float *floorUp);
        bool rs64ViewProj(const DrawParams &p, uint32_t transformsIndex, rs64lights::Mat4 &out);
        bool fillRS64FogShafts(const DrawParams &p, Framebuffer &framebuffer, uint32_t transformsIndex, hlslpp::float2 screenScale, hlslpp::float2 screenOffset, const rs64lights::Sun &sun, const rs64lights::FogParams &fog, bool fogOn, bool hazeOn);
        void recordRS64FogShafts(RenderWorker *worker, const Framebuffer &framebuffer, bool &depthState);
        void bindRS64Traced(RenderWorker *worker, RS64TracedDescriptorSet &set, RenderBuffer *paramsBuffer, uint64_t countOffset, bool countAsFloat);
        void recordRS64ShadowScene(RenderWorker *worker, bool dynamic);
        void recordRS64TerrainBLAS(RenderWorker *worker);
        void recordRS64TerrainSetup(RenderWorker *worker);
        void recordRS64TerrainFrame(RenderWorker *worker);
        void rs64TerrainTextures(TextureCache *textureCache, uint64_t submissionFrame);
        void recordRS64Terrain(RenderWorker *worker, const Framebuffer &framebuffer, const InstanceDrawCall &anchor);
        void endFramebuffers(RenderWorker *worker, const DrawBuffers *drawBuffers, const OutputBuffers *outputBuffers, bool rtEnabled);
        void recordSetup(RenderWorker *worker, std::vector<BufferUploader *> bufferUploaders, RSPProcessor *rspProcessor, VertexProcessor *vertexProcessor, const OutputBuffers *outputBuffers, bool rtEnabled);
        void recordFramebuffer(RenderWorker *worker, uint32_t framebufferIndex);
        void recordRS64Lights(RenderWorker *worker, const Framebuffer &framebuffer, bool &depthState);
        void waitForUploaders();

        // GPU time of the RS64 passes (ROGUESQ_LOG_RT_TIMING=1): begin/end timestamp pairs per pass, averaged and logged every 120 workloads.
        enum RS64TimingPass : uint8_t { RS64TimeScene, RS64TimeShadows, RS64TimeFog, RS64TimeLights, RS64TimeTrace, RS64TimeTemporal, RS64TimeBlur, RS64TimeCount };
        std::unique_ptr<RenderQueryPool> rs64TimingPool;
        uint32_t rs64TimingMarks = 0;
        uint8_t rs64TimingLabels[64] = {};
        double rs64TimingSum[RS64TimeCount] = {};
        uint32_t rs64TimingFrames = 0;
        void rs64TimingBegin(RenderWorker *worker);
        void rs64TimingMark(RenderWorker *worker, uint8_t pass);
        void rs64TimingReport();
        void advanceFrame(bool rtEnabled);

#   if RT_ENABLED
        void resetRaytracing(RaytracingShaderCache *rtShaderCache, const RenderTexture *blueNoiseTexture);
        void updateRaytracingScene(RenderWorker *worker, const RaytracingScene &rtScene);
        void submitRaytracingScene(RenderWorker *worker, RenderTarget *colorTarget, const RaytracingScene &rtScene);
        void setRaytracingConfig(const RaytracingConfiguration &rtConfig, bool resolutionChanged);
#   endif
    };
};