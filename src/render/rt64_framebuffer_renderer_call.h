//
// RT64
//

#pragma once

#include <stdint.h>

#include "render/rt64_shader_common.h"
#include "shared/rt64_rsp_vertex_test_z.h"

namespace RT64 {
    struct InstanceDrawCall {
        enum class Type {
            Unknown,
            Raytracing,
            IndexedTriangles,
            RawTriangles,
            RegularRect,
            FillRect,
            VertexTestZ
        };

        Type type;

        // The RS64 whole-map terrain pass draws here (the GBI's zero-area anchor call); never merged with neighbouring draws.
        bool rs64TerrainAnchor = false;
        // The game draws its terrain without a depth compare (only writing depth), which stands in for a depth clear: the pass clears depth first.
        bool rs64TerrainClearDepth = false;

        // Light the HDR output lifts above paper white: additive blends and the RT lights' self-lit transforms (laser bolts, glow cards, emissive translucents).
        bool rs64Emissive = false;

        union {
            struct {
                uint32_t hitGroupIndex;
                uint32_t queryMask;
                bool cullDisable;
            } raytracing;
            
            struct {
                ShaderDescription shaderDesc;
                const RenderPipeline *pipeline;
                interop::float2 screenScale;
                interop::float2 screenOffset;
                RenderRect scissor;
                uint32_t indexStart;
                uint32_t faceCount;
                bool vertexTestZ : 1;
                bool postBlendDitherNoise : 1;
                bool postBlendDitherNoiseNegative : 1;
            } triangles;

            struct {
                RenderRect rect;

                // A second area cleared with the same value (empty when right <= left).
                RenderRect extra;

                union {
                    RenderColor color;
                    float depth;
                };
            } clearRect;

            interop::RSPVertexTestZCB vertexTestZ;
        };

        InstanceDrawCall() {
            type = Type::Unknown;
        }

        ~InstanceDrawCall() { }
    };
};