//
// RT64
//

#pragma once

#include "render/rt64_buffer_uploader.h"
#include "shared/rt64_extra_params.h"
#include "shared/rt64_gpu_tile.h"
#include "shared/rt64_rdp_params.h"
#include "shared/rt64_render_params.h"
#include "shared/rt64_rsp_fog.h"
#include "shared/rt64_rsp_light.h"
#include "shared/rt64_rsp_lookat.h"
#include "shared/rt64_rsp_viewport.h"

#include "rt64_command_warning.h"
#include "rt64_rs64_lights.h"
#include "rt64_draw_call.h"
#include "rt64_framebuffer_changes.h"
#include "rt64_framebuffer_manager.h"
#include "rt64_framebuffer_pair.h"
#include "rt64_framebuffer_storage.h"
#include "rt64_transform_group.h"

namespace RT64 {
    struct DrawData {
        std::vector<float> posFloats;
        std::vector<float> velFloats;
        std::vector<float> tcFloats;
        std::vector<float> tcVelFloats;
        std::vector<uint8_t> normColBytes;
        std::vector<uint16_t> viewProjIndices;
        std::vector<uint16_t> worldIndices;
        std::vector<uint16_t> fogIndices;
        std::vector<uint16_t> lightIndices;
        std::vector<uint8_t> lightCounts;
        std::vector<uint16_t> lookAtIndices;
        std::vector<uint32_t> faceIndices;
        std::vector<uint32_t> modifyPosUints;
        std::vector<hlslpp::float4> posTransformed;
        std::vector<hlslpp::float3> posScreen;
        std::vector<interop::RDPParams> rdpParams;
        std::vector<interop::ExtraParams> extraParams;
        std::vector<interop::RenderParams> renderParams;
        std::vector<interop::float4x4> viewTransforms;
        std::vector<interop::float4x4> projTransforms;
        std::vector<interop::float4x4> viewProjTransforms;
        std::vector<interop::float4x4> modViewTransforms;
        std::vector<interop::float4x4> modProjTransforms;
        std::vector<interop::float4x4> modViewProjTransforms;
        std::vector<interop::float4x4> prevViewTransforms;
        std::vector<interop::float4x4> prevProjTransforms;
        std::vector<interop::float4x4> prevViewProjTransforms;
        std::vector<interop::float4x4> worldTransforms;
        std::vector<interop::float4x4> prevWorldTransforms;
        std::vector<interop::float4x4> invTWorldTransforms;
        std::vector<interop::float4x4> lerpWorldTransforms;

        // World transforms of camera-facing sprites, which VR turns toward the head.
        std::vector<uint32_t> rs64BillboardTransforms;
        std::vector<interop::RDPTile> rdpTiles;
        std::vector<interop::RDPTile> lerpRdpTiles;
        std::vector<interop::GPUTile> gpuTiles;
        std::vector<DrawCallTile> callTiles;
        std::vector<interop::RSPViewport> rspViewports;
        std::vector<int16_t> viewportClipRatios;
        std::vector<uint16_t> viewportOrigins;
        std::vector<interop::RSPFog> rspFog;
        std::vector<interop::RSPLight> rspLights;
        std::vector<interop::RSPLookAt> rspLookAt;
        std::vector<interop::RSPLookAt> lerpRspLookAt;
        std::vector<LoadOperation> loadOperations;
        std::vector<float> triPosFloats;
        std::vector<float> triTcFloats;
        std::vector<float> triColorFloats;
        std::vector<TransformGroup> transformGroups;
        std::vector<uint32_t> worldTransformGroups;
        std::vector<uint32_t> viewProjTransformGroups;
        std::vector<uint32_t> worldTransformSegmentedAddresses;
        std::vector<uint32_t> worldTransformPhysicalAddresses;
        std::vector<uint32_t> worldTransformVertexIndices;

        uint32_t vertexCount() const {
            return uint32_t(worldIndices.size());
        }

        uint32_t modifyCount() const {
            return uint32_t(modifyPosUints.size()) / 2;
        }

        uint32_t rawTriVertexCount() const {
            return uint32_t(triPosFloats.size()) / 4;
        }

        uint32_t worldTransformVertexCount(uint32_t i) const {
            if (i < (worldTransformVertexIndices.size() - 1)) {
                return worldTransformVertexIndices[i + 1] - worldTransformVertexIndices[i];
            }
            else {
                return vertexCount() - worldTransformVertexIndices[i];
            }
        }
    };

    struct DrawRanges {
        typedef std::pair<size_t, size_t> Range;

        Range posFloats;
        Range velFloats;
        Range tcFloats;
        Range tcVelFloats;
        Range normColBytes;
        Range viewProjIndices;
        Range worldIndices;
        Range fogIndices;
        Range lightIndices;
        Range lightCounts;
        Range lookAtIndices;
        Range faceIndices;
        Range modifyPosUints;
        Range rdpParams;
        Range extraParams;
        Range renderParams;
        Range viewProjTransforms;
        Range worldTransforms;
        Range rdpTiles;
        Range gpuTiles;
        Range callTiles;
        Range rspViewports;
        Range rspFog;
        Range rspLights;
        Range rspLookAt;
        Range loadOperations;
        Range triPosFloats;
        Range triTcFloats;
        Range triColorFloats;
    };

    // The world and view-projection transforms: structured for the passes that read whole matrices, formatted (R32G32B32A32_FLOAT) for RSPProcessCS,
    // which reads them as rows so it binds 7 storage buffers per stage (Raspberry Pi V3D allows 8).
    constexpr RenderBufferFlags TransformBufferFlags = RenderBufferFlag::STORAGE | RenderBufferFlag::FORMATTED;

    struct DrawBuffers {
        BufferPair positionBuffer;
        BufferPair velocityBuffer;
        BufferPair texcoordBuffer;
        BufferPair texcoordVelocityBuffer;
        BufferPair normalColorBuffer;
        BufferPair viewProjIndicesBuffer;
        BufferPair worldIndicesBuffer;
        BufferPair fogIndicesBuffer;
        BufferPair lightIndicesBuffer;
        BufferPair lightCountsBuffer;
        BufferPair lookAtIndicesBuffer;
        BufferPair faceIndicesBuffer;
        BufferPair modifyPosUintsBuffer;
        BufferPair rdpParamsBuffer;
        BufferPair rspParamsBuffer;
        BufferPair extraParamsBuffer;
        BufferPair renderParamsBuffer;
        BufferPair rdpTilesBuffer;
        BufferPair gpuTilesBuffer;
        BufferPair rspViewportsBuffer;
        BufferPair rspFogBuffer;
        BufferPair rspLightsBuffer;
        BufferPair rspLookAtBuffer;
        BufferPair worldTransformsBuffer;
        BufferPair viewProjTransformsBuffer;
        BufferPair prevWorldTransformsBuffer;
        BufferPair invTWorldTransformsBuffer;
        BufferPair triPosBuffer;
        BufferPair triTcBuffer;
        BufferPair triColorBuffer;
    };

    struct ComputedBuffer {
        std::unique_ptr<RenderBuffer> buffer;
        uint64_t allocatedSize = 0;
        uint64_t computedSize = 0;
    };

    struct OutputBuffers {
        ComputedBuffer screenPosBuffer;
        ComputedBuffer genTexCoordBuffer;
        ComputedBuffer shadedColBuffer;
        ComputedBuffer worldPosBuffer;
        ComputedBuffer worldNormBuffer;
        ComputedBuffer worldVelBuffer;
        ComputedBuffer testZIndexBuffer;
    };

    struct DebuggerRenderer {
        bool framebufferDepth;
        int32_t framebufferIndex;
        uint32_t framebufferAddress;
        int32_t globalDrawCallIndex;
        float interpolationWeight;
    };

    struct DebuggerCamera {
        bool enabled;
        uint32_t sceneIndex;
        hlslpp::float4x4 viewMatrix;
        hlslpp::float4x4 invViewMatrix;
        hlslpp::float4x4 projMatrix;
        float nearPlane;
        float farPlane;
        float fov;
    };

    struct SpriteCommand {
        uint32_t fbPairIndex;
        uint32_t projIndex;
        uint32_t callIndex;
        uint32_t callCount;
        uint64_t replacementHash;
    };

    struct Workload {
        uint64_t submissionFrame;
        DrawData drawData;
        DrawRanges drawRanges;
        DrawBuffers drawBuffers;
        OutputBuffers outputBuffers;
        std::vector<FramebufferPair> fbPairs;
        std::vector<CommandWarning> commandWarnings;
        std::vector<SpriteCommand> spriteCommands;
        std::vector<interop::PointLight> pointLights;
        std::vector<rs64lights::Candidate> rs64Lights;
        // The first drawn part of the F1 Lights tab's picked mesh preset (its transform and view), for that preset's gizmo view; UINT32_MAX = none.
        uint32_t rs64MeshPickTransform = UINT32_MAX;
        uint32_t rs64MeshPickView = 0;
        // Light-preset mesh key of each transform a registered model part drew with (the MCP's get_draw / list_draws mesh_key).
        std::unordered_map<uint32_t, std::string> rs64MeshKeys;
        // The light-preset level code of a front-end frame (PresetLights::BriefingRoom / Hangar), else PresetLights::NoLevel (-1).
        int rs64PresetScene = -1;
        rs64lights::Sun rs64Sun;
        rs64lights::Haze rs64Haze;
        rs64lights::TerrainFrame rs64Terrain;
        rs64lights::TerrainPassFrame rs64TerrainPass;
        std::vector<uint32_t> rs64NoCast;
        // Glow-card transforms: their cutout faces never cast (opaque parts on the transform still do).
        std::vector<uint32_t> rs64NoCastCutout;
        // translucentOnly emissive presets: these transforms' translucent draws are self-lit; their opaque draws still cast.
        std::vector<uint32_t> rs64EmissiveXlu;
        // Effect sprites with their own transform that put out light (a sprite preset or the automatic sprite light): the HDR output lifts them as emissive.
        std::vector<uint32_t> rs64EmissiveSprites;
        // Meshes a light preset places lights on (engine exhausts): only the HDR output lifts their translucent draws, the RT passes shade them as usual.
        std::vector<uint32_t> rs64HdrGlow;
        // Flying craft transforms (rs64lights::movingCraft): they cast every frame but stay out of the history snapshots.
        std::vector<uint32_t> rs64Craft;
        // Triangles the RSP clipper dropped as wholly outside the view, kept for the shadow casters while RT shadows are on.
        std::vector<rs64lights::CastOnlyTri> rs64CastOnly;
        // Transform ids whose local frame was rebased this frame (the terrain root dropping its accumulated regrid shift): the previous frame's
        // transform is moved by (x, 0, z) local units before blending, so the id keeps interpolating instead of snapping.
        struct Rebase { uint32_t matrixId; float x; float z; };
        std::vector<Rebase> rs64Rebase;
        // A camera cut: nothing in this workload pairs with the previous frame, so in-between frames show the new shot.
        bool rs64Cut = false;

        // Camera-space x/y over z scale, measured from the sky dome's modelview (1 = none). Cutscene cameras zoom by scaling x and y in the view and
        // let the projection undo it; VR replaces the projection's x/y terms, so the eye view divides it out first.
        float rs64CamZoom = 1.0f;

        // The previous frame's transform for current transform t, in this frame's local frame (rs64Rebase).
        hlslpp::float4x4 rs64PrevInFrame(uint32_t t, const hlslpp::float4x4 &prev) const {
            if (rs64Rebase.empty() || (t >= drawData.worldTransformGroups.size())) {
                return prev;
            }
            const uint32_t id = drawData.transformGroups[drawData.worldTransformGroups[t]].matrixId;
            for (const Rebase &r : rs64Rebase) {
                if (r.matrixId == id) {
                    const hlslpp::float4x4 shift(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, r.x, 0, r.z, 1);
                    return hlslpp::mul(shift, prev);
                }
            }
            return prev;
        }
        // Per game call (callIndex): render-tile TMEM average rgb, w = 1 when valid. Recorded only for GI / reflections hit colours.
        std::vector<hlslpp::float4> rs64CallTex;
        // The render tile of each call whose average is still owed (w bit 4): fullSync takes it from TMEM once the call's own loads have run.
        std::vector<LoadTile> rs64CallTile;
        // Effect sprites whose lights (rs64Lights [first, last)) still owe their frame's brightness weight: fullSync reads it from TMEM once
        // loadCount loads have run, the TMEM the sprite saw, and scales those lights.
        struct RS64SpriteEmission {
            uint32_t loadCount;
            uint32_t first;
            uint32_t last;
            rs64lights::TmemTile color;
            rs64lights::TmemTile mask;
            bool masked;
        };
        std::vector<RS64SpriteEmission> rs64SpriteEmissions;
        size_t rs64SpriteEmissionNext = 0;
        uint32_t fbPairCount;
        uint32_t fbPairSubmitted;
        uint32_t gameCallCount;
        FramebufferChangePool fbChangePool;
        FramebufferStorage fbStorage;
        uint32_t viOriginalRate;
        uint32_t viFrameTicks = 0;
        // VR: a 2D screen (menu, boot screen), rendered once as on desktop and shown on the virtual screen instead of in the 3D view.
        bool vrScreen = false;
        hlslpp::uint2 viFbSize = {};
        float viPixelAspect = 1.0f;
        DebuggerRenderer debuggerRenderer;
        DebuggerCamera debuggerCamera;
        std::multimap<uint32_t, uint32_t> transformIdMap;
        std::multimap<uint32_t, uint32_t> physicalAddressTransformMap;
        std::vector<uint32_t> transformIgnoredIds;
        uint64_t workloadId = 0;
        uint64_t presentId = 0;
        bool paused = false;

        struct {
            uint32_t testZIndexCount = 0;
            float ditherNoiseStrength = 1.0f;
            hlslpp::float2 texcoordWrapPoint = {};
        } extended;

        void reset();
        void resetDrawData();
        void resetDrawDataRanges();
        void resetRSPOutputBuffers();
        void resetWorldOutputBuffers();
        void updateDrawDataRanges();
        void uploadDrawData(RenderWorker *worker, BufferUploader *bufferUploader);
        void updateOutputBuffers(RenderWorker *worker);
        void nextDrawDataRanges();
        void begin(uint64_t submissionFrame);
        bool addFramebufferPair(uint32_t colorAddress, uint8_t colorFmt, uint8_t colorSiz, uint16_t colorWidth, uint32_t depthAddress);
        int currentFramebufferPairIndex() const;
    };
};