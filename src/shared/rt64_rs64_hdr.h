// RT64 - HDR output: the encode pass constants and the brightness curve, shared by RS64HdrEncodePS and the C++ unit test

#pragma once

#include "shared/rt64_hlsl.h"

#ifdef HLSL_CPU
#include <cmath>
namespace interop {
#endif
    // mode: 0 SDR (debug views on an SDR swap chain), 1 scRGB, 2 HDR10. debugView: 0 off, 1 luminance, 2 over peak, 4 split. Nits for paperWhite and peak.
    struct RS64HdrCB {
        float paperWhite;
        float peak;
        float boost;
        uint mode;
        uint debugView;
        float splitX;
        float2 invTarget;
        uint sunLit;
    };

#ifdef HLSL_CPU
    inline float rs64HdrPow(float x, float y) { return std::pow(x, y); }
    inline float rs64HdrLog2(float x) { return std::log2(x); }
#else
    float rs64HdrPow(float x, float y) { return pow(x, y); }
    float rs64HdrLog2(float x) { return log2(x); }
#endif

    // Gamma 2.2, as SDR monitors show the game: the piecewise sRGB curve lifts the shadows and looks washed out in HDR.
    inline float rs64HdrSdrToLinear(float c) {
        return rs64HdrPow((c > 0.0f) ? c : 0.0f, 2.2f);
    }

    inline float rs64HdrLinearToSdr(float c) {
        return rs64HdrPow((c > 0.0f) ? c : 0.0f, 1.0f / 2.2f);
    }

    // Nits for an SDR linear luminance: exact paper-white SDR up to the knee (0.8 of white), above it a quadratic stretch that reaches the peak at white with boost 1.
    inline float rs64HdrSceneNits(float lum, float paperWhite, float peak, float boost) {
        const float y = lum * paperWhite;
        const float knee = 0.8f * paperWhite;
        const float top = (peak > paperWhite) ? peak : paperWhite;
        if ((boost <= 0.0f) || (y <= knee)) {
            return (y < top) ? y : top;
        }

        const float t = (y - knee) / (paperWhite - knee);
        const float stretched = y + boost * t * t * (top - paperWhite);
        return (stretched < top) ? stretched : top;
    }

    // SMPTE ST 2084 (PQ) encode of absolute nits.
    inline float rs64HdrPq(float nits) {
        const float m1 = 0.1593017578125f;
        const float m2 = 78.84375f;
        const float c1 = 0.8359375f;
        const float c2 = 18.8515625f;
        const float c3 = 18.6875f;
        const float y = rs64HdrPow(((nits > 0.0f) ? nits : 0.0f) / 10000.0f, m1);
        return rs64HdrPow((c1 + c2 * y) / (1.0f + c3 * y), m2);
    }

    // One channel of a linear Rec.709 colour in Rec.2020 primaries (ITU-R BT.2087).
    inline float rs64Hdr709To2020(int channel, float r, float g, float b) {
        if (channel == 0) {
            return 0.6274f * r + 0.3293f * g + 0.0433f * b;
        }

        if (channel == 1) {
            return 0.0691f * r + 0.9195f * g + 0.0114f * b;
        }

        return 0.0164f * r + 0.0880f * g + 0.8956f * b;
    }

    // The luminance view's band: 0 at or below paper white, 1-4 spaced evenly in log2 between paper white and the peak, 5 above the peak.
    inline int rs64HdrBand(float nits, float paperWhite, float peak) {
        if (nits <= paperWhite) {
            return 0;
        }

        if (nits > peak * 1.001f) {
            return 5;
        }

        const float span = rs64HdrLog2(((peak > paperWhite) ? peak : paperWhite * 1.001f) / paperWhite);
        const int band = 1 + int(4.0f * rs64HdrLog2(nits / paperWhite) / span);
        return (band > 4) ? 4 : band;
    }
#ifdef HLSL_CPU
};
#endif
