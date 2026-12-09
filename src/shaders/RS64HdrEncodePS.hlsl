// RT64 - HDR output: the SDR game picture at paper white with the highlight stretch, the overlay composited at paper white, the HDR debug views, then encoded for the swap chain

#include "shared/rt64_rs64_hdr.h"

[[vk::push_constant]] ConstantBuffer<RS64HdrCB> gConstants : register(b0);
Texture2D<float4> gGame : register(t1);
Texture2D<float4> gOverlay : register(t2);

static const float3 Rec709Luma = float3(0.2126f, 0.7152f, 0.0722f);

float3 SdrToLinear(float3 c) {
    return float3(rs64HdrSdrToLinear(c.r), rs64HdrSdrToLinear(c.g), rs64HdrSdrToLinear(c.b));
}

float3 LinearToSdr(float3 c) {
    return float3(rs64HdrLinearToSdr(c.r), rs64HdrLinearToSdr(c.g), rs64HdrLinearToSdr(c.b));
}

// Nits for a linear SDR colour: its luminance through the curve, hue kept, no channel past the peak.
float3 SceneNits(float3 lin, float boost) {
    const float paperWhite = gConstants.paperWhite;
    const float lum = dot(lin, Rec709Luma);
    if (lum <= 1.0e-6f) {
        return lin * paperWhite;
    }

    const float nits = rs64HdrSceneNits(lum, paperWhite, gConstants.peak, boost);
    return min(lin * (nits / lum), max(gConstants.peak, paperWhite));
}

float3 BandColour(int band) {
    if (band == 1) return float3(0.1f, 0.3f, 1.0f);
    if (band == 2) return float3(0.1f, 0.9f, 0.2f);
    if (band == 3) return float3(1.0f, 0.9f, 0.1f);
    if (band == 4) return float3(1.0f, 0.15f, 0.1f);
    return float3(1.0f, 0.1f, 1.0f);
}

float4 PSMain(in float4 pos : SV_Position, in float2 uv : TEXCOORD0) : SV_TARGET {
    const int3 px = int3(pos.xy, 0);
    const float3 game = SdrToLinear(gGame.Load(px).rgb);
    const float4 overlay = gOverlay.Load(px);
    const float paperWhite = gConstants.paperWhite;
    float3 nits = SceneNits(game, gConstants.boost);

    if (gConstants.debugView == 1) {
        const float lum = dot(nits, Rec709Luma);
        const int band = rs64HdrBand(lum, paperWhite, gConstants.peak);
        nits = (band == 0) ? float3(lum, lum, lum) : BandColour(band) * paperWhite;
    }
    else if (gConstants.debugView == 2) {
        const float lum = dot(game, Rec709Luma) * paperWhite;
        const bool clipped = max(nits.r, max(nits.g, nits.b)) >= gConstants.peak * 0.99f;
        nits = clipped ? BandColour(5) * paperWhite : float3(lum, lum, lum);
    }
    else if (gConstants.debugView == 4) {
        const float x = pos.x * gConstants.invTarget.x;
        if (abs(x - gConstants.splitX) < gConstants.invTarget.x * 1.5f) {
            nits = float3(paperWhite, paperWhite, paperWhite);
        }
        else if (x < gConstants.splitX) {
            nits = SceneNits(game, 0.0f);
        }
    }

    // ImGui leaves premultiplied colour over a transparent clear.
    nits = SdrToLinear(overlay.rgb) * paperWhite + nits * (1.0f - overlay.a);

    if (gConstants.mode == 1) {
        return float4(nits / 80.0f, 1.0f);
    }

    if (gConstants.mode == 2) {
        const float r = rs64Hdr709To2020(0, nits.r, nits.g, nits.b);
        const float g = rs64Hdr709To2020(1, nits.r, nits.g, nits.b);
        const float b = rs64Hdr709To2020(2, nits.r, nits.g, nits.b);
        return float4(rs64HdrPq(r), rs64HdrPq(g), rs64HdrPq(b), 1.0f);
    }

    return float4(LinearToSdr(saturate(nits / paperWhite)), 1.0f);
}
