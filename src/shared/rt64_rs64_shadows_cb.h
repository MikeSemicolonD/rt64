// RT64 - Constant buffer of RS64ShadowsPS

#pragma once

#include "shared/rt64_hlsl.h"

#ifdef HLSL_CPU
namespace interop {
#endif
    struct RS64ShadowsCB {
        float4x4 viewFromScreen;
        float4 viewport;
        float4 sunDir;
        uint debugMode;
        float strength;
        float tMin;
        float tMax;
        float normalBias;
        float terrainTMinScale;
        uint cutoutDrawCount;
        uint softRays;
        float4 receiverSkip;
        // Soft shadows: tan(sun angular radius), pixels per world unit at unit distance, max blur radius in pixels, terrain receivers (0 off, 1 smooth normals, 2 smooth normals + terminator).
        float4 softParams;
        // Terrain-normal depth window (fraction of view distance), water reflection blur radius (px), unused x2.
        float4 terrainParams;
        // Off-screen casters: view -> viewport clip (frustum test), history slot cameras in this frame's camera space (w = skip radius), slot mask (0x08 << slot).
        float4x4 screenFromView;
        float4 historyCam[4];
        uint historyMask;
        // Sun shadow rays' reach (tMax, or less in the hangar, where only the ship's own parts should shade it).
        float sunTMax;
        // The static terrain map's size in cells (0 without one), for telling its border ring apart.
        uint terrainMapWidth;
        uint terrainMapHeight;
        // AO (rays, range fraction of view distance, strength, min blur px), GI (rays, range fraction, strength, min blur px),
        // reflections (tan roughness cone, range fraction, strength, emissive gain for bounce + reflection), sun colour.
        float4 aoParams;
        float4 giParams;
        float4 reflParams;
        float4 sunColor;
        // Hit colours (patched when the scene is built): hit table count, emissive table count, terrain colour, caster average (rgba8).
        uint4 hitParams;
        // 1 sun shadows, 2 AO, 4 GI, 8 reflections, 16 water reflections, 32 model terminator, 64 half-resolution trace.
        uint featureMask;
        // First water triangle of the static terrain mesh (0 = no water).
        uint waterPrim;
        // Water ripples (RS64WaterRipple.hlsli): clock in seconds, wrapped at its loop, and slope strength (0 = flat water).
        float rippleTime;
        float rippleStrength;
        // The frame's vertex fog (RSPFog mul, offset; z = 1 when valid) and colour, for fogging what water reflects as the view fogs it.
        float4 fogParams;
        float4 fogColor;
        // Sky dome averages near the horizon and overhead (rgb: a missed water ray takes the drawn sky pixel, or the fog colour, or skyHorizon without fog). skyZenith.w: sky reflection strength (0 = off). skyHorizon.w: cast shadow strength on water.
        float4 skyHorizon;
        float4 skyZenith;
        // The sky dome as a sphere in camera space (centre, radius; w = 0 when unknown): where a missed water reflection ray meets the drawn sky.
        float4 skyDome;
        // x: how lit the frame's terrain is (rs64lights::terrainSceneLight), which the water's reflection follows into a fade to black.
        float4 sceneLight;
    };
#ifdef HLSL_CPU
};
#endif
