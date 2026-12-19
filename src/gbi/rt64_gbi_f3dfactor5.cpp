// RT64 - F3DFACTOR5 GBI module
// HLE for Factor 5's custom RSP microcode: inherits the F3DEX dispatch table and overrides the opcodes Factor 5 reuses. Opcode map and DL grammar: docs/reference/factor5-gbi.md and f5-model-dl-spec.md in the Rogue Squadron 64 Recompiled repo.

#include "rt64_gbi_f3dfactor5.h"
#include "rt64_gbi_f3dfactor5_internal.h"

#include "hle/rt64_state.h"
#include "hle/rt64_rdp.h"
#include "hle/rt64_rsp.h"
#include "hle/rt64_rs64_cable.h"
#include "hle/rt64_rs64_lights.h"
#include "hle/rt64_rs64_crosshair.h"
#include "hle/rt64_rs64_hud.h"
#include "hle/rt64_rs64_mcp.h"
#include "hle/rt64_rs64_vr.h"

#include "rt64_gbi_f3dex.h"
#include "rt64_gbi_f3d.h"
#include "rt64_gbi_rdp.h"

#include "shared/rt64_f3d_defines.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <utility>
#include <set>
#include <unordered_set>
#include <unordered_map>
#include <cmath>
#include <chrono>

// g_f5_task_hops/faces: previous task's chunk transitions and emitted faces (diagnostic).
extern "C" { volatile unsigned g_most_drawn_fb = 0; }
extern "C" { volatile unsigned g_most_drawn_fb_width = 0; }
extern "C" { volatile unsigned long long g_most_drawn_fb_ms = 0; }
extern "C" { volatile unsigned g_f5_task_hops = 0; }
extern "C" { volatile unsigned g_f5_task_faces = 0; }
extern "C" { volatile unsigned g_f5_heur[4] = {}; }
extern "C" { volatile int g_explosion_hold = 0; }

namespace RT64 {
    namespace GBI_F3DFACTOR5 {
        // ---------------------------------------------------------------- gates
        static GBIFunction s_mw_orig = nullptr;

        // ROGUESQ_LOG_GBI=1 enables per-handler diagnostic logs.
        bool gbi_log_enabled() {
            static bool s = rs64env::on("ROGUESQ_LOG_GBI", false);
            return s;
        }

        // ROGUESQ_F5_NATIVE=0 turns the geometry emission off (parse-only).
        static bool f5_native_active() {
            static bool s = rs64env::on("ROGUESQ_F5_NATIVE", true);
            return s;
        }

        // ROGUESQ_LOG_FACE_UV=1: log every textured F5 face (texture addr, tile
        // fmt/size, raw + decoded UVs, object-space vertex positions) and every
        // matrix load. Diagnostic for the rotated/zoomed 3D glyph strip on the
        // name-entry screen vs the model-texture bug (transform-vs-UV).
        static bool face_uv_log_enabled() {
            static bool s = rs64env::on("ROGUESQ_LOG_FACE_UV", false);
            return s;
        }

        // ---- Per-object node-id map for frame interpolation (ROGUESQ_F5_NODE_ID) ----
        // The game writes each scene node's world matrix into a double-buffered ring (buffer A
        // 0x80700040+, buffer B 0x80710040+, 0x40-stride submit-order slots). A game-side hook on
        // traverseSceneGraphRecursive's matrix-write site calls rs64_f5_map_node(ringDst, nodeId)
        // per object, so op_01_matrix can stamp the stable scene-node identity as the interpolation
        // matrixId and pair the same object across frames regardless of submit-order shuffle. The
        // map is rebuilt every frame (a buffer's map clears when its slot 0 is written), so it can't
        // accumulate the stale mappings that made the earlier persistent pointer map warp.
        static bool f5_node_id_enabled() {
            static bool s = rs64env::on("ROGUESQ_F5_NODE_ID", true);
            return s;
        }
        // The terrain root re-centers in whole grid cells (node+0x40/+0x48, integral) while its tiles shift the opposite way.
        // ROGUESQ_F5_REGRID_COMP folds the accumulated shift L into every vertex under the root (+L) and its transform (-L) so the transform stays continuous; without it (or before k is learned) the id changes instead.
        struct F5Regrid {
            float x = 0, z = 0, dx = 0, dz = 0, k = 0;
            uint32_t gen = 0;
            int32_t lx = 0, lz = 0;
            bool pendingK = false, moved = false, haveT = false;
            float prevT[3] = {}, prevD[3] = {};
            uint64_t lastTask = 0;
        };
        static std::unordered_map<uint32_t, F5Regrid> s_regrid;
        static uint32_t s_regrid_cur = 0;
        // Interpolation id of the static terrain pass's anchor (the whole map); the 0x9 namespace is its alone.
        static constexpr uint32_t F5_TERRAIN_ANCHOR_ID = 0x90000001u;
        // The anchor's generation: bumped when the map's placement in the anchor's frame (origin * 512 - offset) changes with no rebase to carry
        // the previous transform over (a cut, a new root node, a snap before k is learned), so the map never blends across the jump.
        static uint32_t s_anchor_gen = 0;
        // The task drawn over a 2D backdrop (the N64 logo before its explosion); its terrain records are dropped.
        static uint64_t s_backdrop_task = ~0ull;
        static uint64_t s_rebase_task = ~0ull;
        static uint32_t f5_terrain_anchor_id() {
            return F5_TERRAIN_ANCHOR_ID | ((s_anchor_gen & 0xFu) << 20);
        }
        // A root node whose shift L just dropped to 0, and the dropped L; taken by the id stamp of the same load.
        struct F5Rebase { uint32_t node = 0; float x = 0, z = 0; };
        static F5Rebase s_rebase;
        // A root node whose re-center jumped farther than flight moves in a frame (a camera cut); its id stamp marks the workload (Workload::rs64Cut).
        static uint32_t s_cut_node = 0;
        // Inverse of this frame's (compensated) terrain-root transform: maps camera space to a world-stable frame for matching particles.
        static hlslpp::float4x4 s_world_from_view;
        static uint64_t s_world_task = ~0ull;
        // The camera for predicting world-fixed faces (f5_baked_face_id): this task's compensated root transform and the last task's inverse.
        static hlslpp::float4x4 s_cam_view_from_world, s_cam_world_from_view_prev;
        static uint64_t s_cam_task = ~0ull, s_cam_prev_task = ~0ull, s_cam_jump_task = ~0ull;
        static int32_t s_mv_off_x = 0, s_mv_off_z = 0;
        static float s_root_x = 0.0f, s_root_z = 0.0f;
        static bool s_root_valid = false;
        // This frame's terrain root transform still has the previous grid although its node moved (f5_regrid_after_load).
        static bool s_root_lag = false;
        static uint64_t s_root_lag_task = ~0ull;
        static bool f5_regrid_comp_enabled() {
            static const bool s = rs64env::on("ROGUESQ_F5_REGRID_COMP", true);
            return s;
        }
        static uint32_t f5_node_regrid_generation(const uint8_t* ram, uint32_t node) {
            static const bool s_on = rs64env::on("ROGUESQ_F5_REGRID_SNAP", true);
            s_regrid_cur = 0;
            if (!s_on) return 0;
            union { uint32_t u; float f; } a, b;
            a.u = rd_be_u32(ram, node + 0x40u);
            b.u = rd_be_u32(ram, node + 0x48u);
            if ((a.f != std::floor(a.f)) || (b.f != std::floor(b.f)) || !std::isfinite(a.f) || !std::isfinite(b.f)) return 0;
            // Every stamped node lands here, so the table fills; keep the roots that learned k, or the terrain root relearns it and bumps its id
            // (a terrain snap) on every grid re-center meanwhile.
            if (s_regrid.size() > 1024) {
                for (auto it = s_regrid.begin(); it != s_regrid.end();) {
                    it = (it->second.k > 0.0f) ? std::next(it) : s_regrid.erase(it);
                }
                if (s_regrid.size() > 1024) {
                    s_regrid.clear();
                }
            }
            auto ins = s_regrid.try_emplace(node);
            F5Regrid& e = ins.first->second;
            s_regrid_cur = node;
            e.moved = false;
            if (ins.second) {
                e.x = a.f;
                e.z = b.f;
                return 0;
            }
            if ((e.x != a.f) || (e.z != b.f)) {
                e.dx = a.f - e.x;
                e.dz = b.f - e.z;
                e.x = a.f;
                e.z = b.f;
                e.moved = true;
                // Flight re-centers one cell (2 root units) at a time; 3+ cells at once is a camera cut, which must not blend the two shots.
                if ((std::fabs(e.dx) > 4.0f) || (std::fabs(e.dz) > 4.0f)) {
                    e.lx = e.lz = 0;
                    e.gen = (e.gen + 1) & 0xFu;
                    e.moved = false;
                    e.haveT = false;
                    s_cut_node = node;
                }
                else if (f5_regrid_comp_enabled() && (e.k > 0.0f)) {
                    e.lx += (int32_t)std::lround(e.dx * e.k);
                    e.lz += (int32_t)std::lround(e.dz * e.k);
                    // L must fit the records' int16 vertices, so it drops back to 0 past 16 cells. The id stays: the stamp records the dropped
                    // shift for RT64 to move the previous transform by (Workload::rs64Rebase), or the terrain snapped ahead and back for a frame.
                    if ((std::abs(e.lx) > 8192) || (std::abs(e.lz) > 8192)) {
                        static const bool s_rebaseInterp = rs64env::on("ROGUESQ_F5_REBASE_INTERP", true);
                        if (s_rebaseInterp) {
                            s_rebase = { node, (float)e.lx, (float)e.lz };
                        }
                        else {
                            e.gen = (e.gen + 1) & 0xFu;
                        }

                        e.lx = e.lz = 0;
                    }
                }
                else {
                    e.lx = e.lz = 0;
                    e.gen = (e.gen + 1) & 0xFu;
                    e.pendingK = f5_regrid_comp_enabled();
                }
            }
            return e.gen;
        }
        // After a modelview load: learn k (local units per root unit) from the first re-center jump, then apply -L to the root transform.
        static void f5_regrid_after_load(State* state) {
            s_mv_off_x = s_mv_off_z = 0;
            s_root_valid = false;
            if (s_regrid_cur == 0) return;
            auto it = s_regrid.find(s_regrid_cur);
            s_regrid_cur = 0;
            if (it == s_regrid.end()) return;
            F5Regrid& e = it->second;
            auto& m = state->rsp->modelMatrixStack[state->rsp->modelMatrixStackSize - 1];
            const float t[3] = { (float)m[3][0], (float)m[3][1], (float)m[3][2] };
            const bool cont = e.haveT && (e.lastTask + 1 == state->displayListCounter);
            // On a re-center frame the game's root transform sometimes still has the previous grid (it jumps a frame later): its jump falls short of k.
            if (e.moved && cont && (e.k > 0.0f)) {
                float jw = 0.0f, ww = 0.0f;
                for (int c = 0; c < 3; ++c) {
                    const float w = e.dx * (float)m[0][c] + e.dz * (float)m[2][c];
                    jw += (t[c] - e.prevT[c] - e.prevD[c]) * w;
                    ww += w * w;
                }

                s_root_lag = (ww > 1e-6f) && ((jw / ww) < (0.5f * e.k));
                s_root_lag_task = state->displayListCounter;
            }

            if (e.pendingK && e.moved && cont) {
                float w[3], j[3], jw = 0, ww = 0;
                for (int c = 0; c < 3; ++c) {
                    w[c] = e.dx * (float)m[0][c] + e.dz * (float)m[2][c];
                    j[c] = t[c] - e.prevT[c] - e.prevD[c];
                    jw += j[c] * w[c];
                    ww += w[c] * w[c];
                }
                const float k = (ww > 1e-6f) ? (jw / ww) : 0.0f;
                const float p2 = std::exp2(std::round(std::log2(std::max(k, 1.0f))));
                if ((k > 1.0f) && (k < 65536.0f) && (std::fabs(k - p2) < 0.1f * p2)) {
                    e.k = p2;
                    e.pendingK = false;
                }
            }
            if (cont && !e.moved) {
                for (int c = 0; c < 3; ++c) e.prevD[c] = t[c] - e.prevT[c];
            }
            for (int c = 0; c < 3; ++c) e.prevT[c] = t[c];
            e.haveT = true;
            e.lastTask = state->displayListCounter;
            // Until a lagging root transform takes the new grid, keep the previous compensation, so the compensated transform stays continuous.
            const bool lagNow = s_root_lag && (s_root_lag_task == state->displayListCounter) && (e.k > 0.0f);
            const int32_t lx = lagNow ? (e.lx - (int32_t)std::lround(e.dx * e.k)) : e.lx;
            const int32_t lz = lagNow ? (e.lz - (int32_t)std::lround(e.dz * e.k)) : e.lz;
            if (f5_regrid_comp_enabled() && ((lx != 0) || (lz != 0))) {
                const hlslpp::float4x4 shift(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, (float)-lx, 0, (float)-lz, 1);
                m = hlslpp::mul(shift, m);
                s_mv_off_x = lx;
                s_mv_off_z = lz;
            }
            if (rs64lights::config().shadows && rs64lights::config().log) {
                static uint32_t s_sunLog = 0;
                const auto& sun = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64Sun;
                if (sun.valid && ((++s_sunLog % 120) == 1)) {
                    std::fprintf(stderr, "[rt-shadows] sun cam=(%.3f,%.3f,%.3f) rootRows x=(%.3f,%.3f,%.3f) y=(%.3f,%.3f,%.3f) z=(%.3f,%.3f,%.3f)\n",
                        sun.dir[0], sun.dir[1], sun.dir[2], (float)m[0][0], (float)m[0][1], (float)m[0][2], (float)m[1][0], (float)m[1][1], (float)m[1][2], (float)m[2][0], (float)m[2][1], (float)m[2][2]);
                }
            }
            s_root_x = e.x;
            s_root_z = e.z;
            s_root_valid = true;
            if ((e.k > 0.0f) || (e.gen != 0)) {
                s_world_from_view = hlslpp::inverse(m);
                s_world_task = state->displayListCounter;
            }

            // The camera for predicting world-fixed faces, published from the first frame; a new root, a generation change or a re-center the
            // compensation did not absorb breaks its continuity for one task.
            static uint32_t s_camNode = 0, s_camGen = 0;
            if (s_cam_task != state->displayListCounter) {
                s_cam_world_from_view_prev = hlslpp::inverse(s_cam_view_from_world);
                s_cam_prev_task = s_cam_task;
                if ((it->first != s_camNode) || (e.gen != s_camGen) || (e.moved && !(e.k > 0.0f))) {
                    s_cam_jump_task = state->displayListCounter;
                }

                s_camNode = it->first;
                s_camGen = e.gen;
            }

            s_cam_view_from_world = m;
            s_cam_task = state->displayListCounter;
        }
        // Sprites drawn per node id last frame. A node drawing many sprites is a particle system (smoke trail) whose puffs are baked per frame; tweening its transform slides them, so it gets no id.
        static std::unordered_map<uint32_t, uint32_t> s_sprites_cur, s_sprites_prev;
        static uint32_t s_mv_candidate_id = 0;
        static uint32_t s_mv_last_w1 = 0;
        // DL address of the face command being drawn, for faces the game tagged at emission (buildOrientedFaceGeometry hook).
        static uint32_t s_face_cmd_dl = 0;
        // Particles tracked across frames: each sprite takes the id of the previous-frame sprite nearest its predicted position, so pairing survives fast camera motion.
        struct F5WorldSprite { float x, y, z, r, vx, vy, vz; uint32_t node; float lx, ly, lz, lr, lvx, lvy, lvz; uint32_t ord, id; bool used; };
        static std::vector<F5WorldSprite> s_wsprites_cur, s_wsprites_prev;
        static uint32_t s_wsprite_next = 1;
        // ROGUESQ_LOG_INTERP_PAIR: per-frame face-sprite id outcomes (new face, gen bump by gap / flipbook restart / jump, continued).
        static uint32_t s_faceStats[5] = {};
        static void f5_sprite_count_rotate(State* state) {
            static uint64_t s_task = ~0ull;
            if (state->displayListCounter != s_task) {
                static const bool s_log = rs64env::on("ROGUESQ_LOG_INTERP_PAIR", false);
                if (s_log && (s_faceStats[0] + s_faceStats[1] + s_faceStats[2] + s_faceStats[3] + s_faceStats[4]) > 0) {
                    std::fprintf(stderr, "[facesprite] new=%u gap=%u restart=%u jump=%u cont=%u\n", s_faceStats[0], s_faceStats[1], s_faceStats[2], s_faceStats[3], s_faceStats[4]);
                }
                for (uint32_t& v : s_faceStats) v = 0;
                s_task = state->displayListCounter;
                s_sprites_prev.swap(s_sprites_cur);
                s_sprites_cur.clear();
                s_wsprites_prev.swap(s_wsprites_cur);
                s_wsprites_cur.clear();
            }
        }
        // Id for a sprite from the mesh face that emitted it (per node, since instanced models share faces). A new generation starts when the
        // face was not drawn last frame, its flipbook restarts (texture address drops back) or it jumps far beyond its size: the pool slot was reused.
        static uint32_t f5_face_sprite_id(State* state, uint32_t face, uint32_t node, uint32_t tex, float cx, float cy, float cz, float half) {
            static const bool s_on = rs64env::on("ROGUESQ_F5_SPRITE_FACE_ID", true);
            if (!s_on || (face < 0x80000000u)) return 0;
            struct Entry { uint64_t task; uint32_t tex, gen; float x, y, z, half, vx, vy, vz; };
            static std::unordered_map<uint64_t, Entry> s_faces;
            if (s_faces.size() > 8192) s_faces.clear();
            const uint64_t key = ((uint64_t)node << 32) | face;
            auto ins = s_faces.try_emplace(key, Entry{ 0, tex, 0, cx, cy, cz, half, 0, 0, 0 });
            Entry& e = ins.first->second;
            bool newGen = false;
            if (!ins.second) {
                // Distances are measured from where last frame's motion predicts the sprite, so fast sparks and debris keep their id; only an unpredicted jump means the slot was reused.
                const float dx = cx - (e.x + e.vx), dy = cy - (e.y + e.vy), dz = cz - (e.z + e.vz);
                const bool gap = (e.task + 1 != state->displayListCounter) && (e.task != state->displayListCounter);
                // A new puff respawned in the slot starts small; a looping flipbook keeps its size and place.
                const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                const bool shrank = half < 0.7f * e.half;
                const bool restart = (tex < e.tex) && ((e.tex - tex) < 0x20000u) && ((dist > 1.5f * std::max(half, 1.0f)) || shrank);
                const bool noVelocity = (e.vx == 0.0f) && (e.vy == 0.0f) && (e.vz == 0.0f);
                // A shrinking spark that lands where its motion predicts is the same particle (Sullust lava bursts halve in size every frame).
                const bool onPath = !noVelocity && (dist <= 0.5f * std::sqrt(e.vx * e.vx + e.vy * e.vy + e.vz * e.vz));
                const bool respawn = (half < 0.5f * e.half) && !onPath;
                const bool jump = dist > (noVelocity ? 12.0f : 4.0f) * std::max(half, 1.0f);
                if (gap || restart || respawn || jump) {
                    e.gen++;
                    newGen = true;
                }
                s_faceStats[gap ? 1 : (restart || respawn) ? 2 : jump ? 3 : 4]++;
            }
            else {
                s_faceStats[0]++;
                newGen = true;
            }
            e.vx = newGen ? 0.0f : (cx - e.x);
            e.vy = newGen ? 0.0f : (cy - e.y);
            e.vz = newGen ? 0.0f : (cz - e.z);
            e.task = state->displayListCounter;
            e.half = half;
            e.tex = tex;
            e.x = cx;
            e.y = cy;
            e.z = cz;
            const uint32_t h = (face * 0x9E3779B1u) ^ (node * 0x85EBCA6Bu) ^ (e.gen * 0xC2B2AE35u);
            return 0x60000000u | (h & 0x0FFFFFFFu);
        }

        // Returns a persistent id for a sprite at local centre (cx,cy,cz) with local half-size `half` under node `node` (0 = none), or 0 to leave it to the auto matcher.
        // Matches first in the node's local space (sprites riding a moving object, e.g. engine glows), then in the world-stable frame (puffs left behind by an emitter or camera).
        static uint32_t f5_world_sprite_id(State* state, const hlslpp::float4x4& model, uint32_t node, uint32_t ordinal, float cx, float cy, float cz, float half) {
            static const bool s_on = rs64env::on("ROGUESQ_F5_SPRITE_WORLD_MATCH", true);
            if (!s_on) return 0;
            const bool haveWorld = (s_world_task == state->displayListCounter);
            const float lr = std::max(half, 1.0f);
            float wx = 0, wy = 0, wz = 0, r = 0;
            if (haveWorld) {
                const hlslpp::float4 view = hlslpp::mul(hlslpp::float4(cx, cy, cz, 1.0f), model);
                const hlslpp::float4 world = hlslpp::mul(view, s_world_from_view);
                wx = (float)world.x;
                wy = (float)world.y;
                wz = (float)world.z;
                r = std::max(half * (float)hlslpp::length(model[0].xyz) * (float)hlslpp::length(s_world_from_view[0].xyz), 1.0f);
            }
            auto nearest = [&](bool local) -> F5WorldSprite* {
                F5WorldSprite* best = nullptr;
                float bestD = 0.0f;
                for (F5WorldSprite& p : s_wsprites_prev) {
                    if (p.used || (local && (p.node != node))) continue;
                    // Compare against where the particle should be now given last frame's motion.
                    const float dx = local ? (p.lx + p.lvx - cx) : (p.x + p.vx - wx), dy = local ? (p.ly + p.lvy - cy) : (p.y + p.vy - wy), dz = local ? (p.lz + p.lvz - cz) : (p.z + p.vz - wz);
                    const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const float lim = 1.25f * (local ? std::max(lr, p.lr) : std::max(r, p.r));
                    if ((d <= lim) && ((best == nullptr) || (d < bestD))) {
                        best = &p;
                        bestD = d;
                    }
                }
                return best;
            };
            // Emitters draw their particles in a stable order, so the previous sprite in the same slot wins when it is still within reach; nearest-neighbour alone lets overlapping puffs trade ids (a wobble).
            F5WorldSprite* best = nullptr;
            if (node != 0) {
                for (F5WorldSprite& p : s_wsprites_prev) {
                    if (p.used || (p.node != node) || (p.ord != ordinal)) continue;
                    const float dx = p.lx + p.lvx - cx, dy = p.ly + p.lvy - cy, dz = p.lz + p.lvz - cz;
                    if (std::sqrt(dx * dx + dy * dy + dz * dz) <= 1.25f * std::max(lr, p.lr)) best = &p;
                    break;
                }
                if (best == nullptr) best = nearest(true);
            }
            if ((best == nullptr) && haveWorld) {
                best = nearest(false);
            }
            if ((best == nullptr) && !haveWorld && (node == 0)) return 0;
            uint32_t id;
            F5WorldSprite cur{ wx, wy, wz, r, 0, 0, 0, node, cx, cy, cz, lr, 0, 0, 0, ordinal, 0, false };
            if (best != nullptr) {
                best->used = true;
                id = best->id;
                if (haveWorld && (best->r > 0.0f)) {
                    cur.vx = wx - best->x;
                    cur.vy = wy - best->y;
                    cur.vz = wz - best->z;
                }
                if (best->node == node) {
                    cur.lvx = cx - best->lx;
                    cur.lvy = cy - best->ly;
                    cur.lvz = cz - best->lz;
                }
            }
            else {
                id = 0x50000000u | (s_wsprite_next++ & 0x0FFFFFFFu);
            }
            cur.id = id;
            if (s_wsprites_cur.size() < 4096) s_wsprites_cur.push_back(cur);
            return id;
        }
        static bool f5_node_sprite_dense(State* state, uint32_t id) {
            static const bool s_on = !rs64env::on("ROGUESQ_F5_SPRITE_XFORM", true);
            if (!s_on) return false;
            f5_sprite_count_rotate(state);
            auto it = s_sprites_prev.find(id);
            return (it != s_sprites_prev.end()) && (it->second > 2);
        }
        // Every 0x40 slot of a 64 KB ring buffer: at long draw distances a frame passes 256 matrices, and later objects lost their ids to AUTO pairing.
        static constexpr uint32_t F5_NODE_MAP_SLOTS = (0x10000u - 0x40u) / 0x40u;
        static uint32_t s_node_map[4][F5_NODE_MAP_SLOTS] = {};   // [buffer][slot] = stamped id (0 = leave AUTO)
        // Per ring slot: id that replaces the node id (0 = none). Set for tow cable segments.
        static uint32_t s_node_alias[4][F5_NODE_MAP_SLOTS] = {};
        static rs64cable::CableRoles s_cable_roles;
        static bool f5_cable_ids_enabled() {
            static const bool s = rs64env::on("ROGUESQ_F5_CABLE_IDS", true);
            return s;
        }
        // A node only gets an interpolation id if it existed last frame (stable). Transient nodes
        // (per-frame terrain tessellation, just-spawned objects) are not paired by id â€” they fall
        // back to AUTO geometric matching, which handles deforming terrain far better than a
        // never-matching linear id (that would drop interpolation and stutter).
        static std::unordered_set<uint32_t> s_nodes_prev, s_nodes_cur;
        // Two double-buffered matrix rings: the flight scene at 0x700000/0x710000 and a second one (menus, overlays) at 0x770000/0x780000. -1 = not a ring address.
        static inline int f5_ring_buffer(uint32_t off) {
            switch (off >> 16) {
                case 0x70: return 0;
                case 0x71: return 1;
                case 0x77: return 2;
                case 0x78: return 3;
                default: return -1;
            }
        }
        static inline int f5_ring_slot(uint32_t off) {
            const uint32_t rel = (off & 0xFFFFu);
            if (rel < 0x40u) return -1;
            const uint32_t s = (rel - 0x40u) / 0x40u;
            return s < F5_NODE_MAP_SLOTS ? (int)s : -1;
        }
        void f5_map_node_impl(uint32_t ringDst, uint32_t nodeId) {
            const uint32_t off = ringDst & 0x00FFFFFFu;
            const int buf = f5_ring_buffer(off);
            if (buf < 0) {
                static const bool s_lg = rs64env::on("ROGUESQ_LOG_INTERP_PAIR", false);
                static uint32_t s_n = 0;
                if (s_lg && ((++s_n % 200) == 1)) std::fprintf(stderr, "[nodemap-outside] dst=%08X node=%08X count=%u\n", ringDst, nodeId, s_n);
                return;
            }
            const int slot = f5_ring_slot(off);
            if (slot < 0) return;
            // Each ring flips buffers every frame; the first write of a frame need not be slot 0 (cinematics start later in the ring).
            static int s_last_buf[2] = { -1, -1 };
            const int ring = buf >> 1;
            if (buf != s_last_buf[ring]) {
                s_last_buf[ring] = buf;
                for (uint32_t i = 0; i < F5_NODE_MAP_SLOTS; ++i) s_node_map[buf][i] = 0;
                for (uint32_t i = 0; i < F5_NODE_MAP_SLOTS; ++i) s_node_alias[buf][i] = 0;
                if (ring == 0) {
                    s_nodes_prev.swap(s_nodes_cur);
                    s_nodes_cur.clear();
                    s_cable_roles.onFrame();
                }
            }
            s_nodes_cur.insert(nodeId);
            // With ROGUESQ_F5_NODE_STABLE_ONLY=1 a node gets an id only once it existed last frame; off by default, since an id from the first frame lets a new object pair one frame sooner (measured fewer unpaired draws).
            static const bool s_stable_only = rs64env::on("ROGUESQ_F5_NODE_STABLE_ONLY", false);
            s_node_map[buf][slot] = (!s_stable_only || s_nodes_prev.count(nodeId)) ? nodeId : 0u;
            s_node_alias[buf][slot] = (f5_cable_ids_enabled() && (ring == 0)) ? s_cable_roles.aliasFor(nodeId) : 0u;
            { static const bool s_lg = rs64env::on("ROGUESQ_LOG_INTERP_PAIR", false);
              static uint32_t s_frames = 0, s_hits = 0, s_subs = 0;
              if (s_lg && (ring == 0) && (s_node_alias[buf][slot] != 0)) s_hits++;
              if (s_lg && (ring == 0) && (slot == 0)) s_subs += (s_cable_roles.framesSinceSubmit <= 1) ? s_cable_roles.n : 0;
              if (s_lg && (ring == 0) && (slot == 0) && (++s_frames % 60) == 0) { std::fprintf(stderr, "[cable] submitted/60f=%u matched/60f=%u\n", s_subs, s_hits); s_hits = 0; s_subs = 0; } }
        }
        // Moves each vertex along its view ray onto the plane whose screen depth is `depth` (posScreen.z units), so a zSource=PRIM face can draw with per-vertex depth that follows frame interpolation.
        // Screen x/y are unchanged. Returns false (leaving the verts alone) when the projection's origin is not the eye or a vertex is behind the camera.
        static bool f5_flatten_to_depth(State* state, RSP::Vertex* v, int n, float depth) {
            const hlslpp::float4x4 &model = state->rsp->modelMatrixStack[state->rsp->modelMatrixStackSize - 1];
            const hlslpp::float4x4 &proj = state->rsp->viewProjMatrixStack[state->rsp->projectionMatrixStackSize - 1];
            const auto &vp = state->rsp->viewportStack[state->rsp->viewportStackSize - 1];
            if ((std::fabs((float)proj[3][0]) > 1e-3f) || (std::fabs((float)proj[3][1]) > 1e-3f) || (std::fabs((float)proj[3][3]) > 1e-3f) || (std::fabs(vp.scale.z) < 1e-6f)) {
                return false;
            }
            const float d = (depth - vp.translate.z) / vp.scale.z;
            const float bz = (float)proj[3][2];
            const hlslpp::float4x4 inv = hlslpp::inverse(model);
            int16_t out[8][3];
            for (int k = 0; k < n; ++k) {
                const hlslpp::float4 c = hlslpp::mul(hlslpp::float4((float)v[k].x, (float)v[k].y, (float)v[k].z, 1.0f), model);
                const hlslpp::float4 clip = hlslpp::mul(c, proj);
                const float zc = (float)clip.z - bz, wc = (float)clip.w;
                const float denom = zc - d * wc;
                if ((wc <= 1e-3f) || (std::fabs(denom) < 1e-9f)) {
                    return false;
                }
                const float s = -bz / denom;
                if (!(s > 0.01f) || !(s < 100.0f)) {
                    return false;
                }
                const hlslpp::float4 p = hlslpp::mul(hlslpp::float4((float)c.x * s, (float)c.y * s, (float)c.z * s, 1.0f), inv);
                for (int a = 0; a < 3; ++a) {
                    const float f = std::round((float)p[a]);
                    if ((f < -32768.0f) || (f > 32767.0f)) {
                        return false;
                    }
                    out[k][a] = (int16_t)f;
                }
            }
            for (int k = 0; k < n; ++k) {
                v[k].x = out[k][0];
                v[k].y = out[k][1];
                v[k].z = out[k][2];
            }
            return true;
        }

        // Id for a face drawn under a fixed non-scene-node matrix (searchlight shafts and glows): the game bakes its camera-space position into the verts every frame, so only vertex interpolation can smooth it.
        // Tracked by position: each face takes the id of the previous-frame face with the same texture and vertex count nearest its predicted position (world frame when the terrain root gives one, else camera space),
        // within its size; otherwise a fresh id, so a light pops rather than blending into a different one. 0 = leave as is.
        static uint32_t f5_baked_face_id(State* state, const RSP::Vertex* v, int n) {
            static const bool s_on = rs64env::on("ROGUESQ_F5_BAKED_VTX_INTERP", true);
            if (!s_on || (n <= 0)) {
                return 0;
            }
            // Two tracking points: the centroid (stable for glows rebuilt facing the camera around their centre) and the shortest-edge midpoint (stable for light shafts, whose narrow lamp end stays put while the far end swings).
            struct Face { uint32_t tex, n, id, ord; bool world, used; float x, y, z, vx, vy, vz, r, ax, ay, az, avx, avy, avz; };
            static std::vector<Face> s_prev, s_cur;
            static std::unordered_map<uint32_t, uint32_t> s_ord;
            static std::unordered_map<uint64_t, size_t> s_prevBySlot;
            static uint64_t s_task = ~0ull;
            static uint64_t s_prevTask = ~0ull;
            static uint32_t s_next = 1;
            if (state->displayListCounter != s_task) {
                s_prevTask = s_task;
                static const bool s_lgf = rs64env::on("ROGUESQ_LOG_INTERP_PAIR", false);
                if (s_lgf && !s_cur.empty()) {
                    std::map<uint32_t, int> perTex;
                    for (const Face& f : s_cur) perTex[f.tex]++;
                    std::string line = "[baked-frame] task=" + std::to_string(s_task);
                    for (auto& kv : perTex) { char buf[32]; std::snprintf(buf, sizeof(buf), " %06X:%d", kv.first, kv.second); line += buf; }
                    std::fprintf(stderr, "%s\n", line.c_str());
                }
                s_task = state->displayListCounter;
                s_prev.swap(s_cur);
                s_cur.clear();
                s_ord.clear();
                s_prevBySlot.clear();
                for (size_t i = 0; i < s_prev.size(); ++i) s_prevBySlot[((uint64_t)s_prev[i].tex << 32) | s_prev[i].ord] = i;
            }
            const hlslpp::float4x4 &model = state->rsp->modelMatrixStack[state->rsp->modelMatrixStackSize - 1];
            // Tracked in camera space: through the terrain-root world frame 13% of frames lost every searchlight glint (the root transform jumps), which drew
            // them unblended and jittered in place; camera space misses 0.7%.
            const bool world = false;
            float cx = 0, cy = 0, cz = 0;
            for (int k = 0; k < n; ++k) {
                cx += v[k].x;
                cy += v[k].y;
                cz += v[k].z;
            }
            cx /= n;
            cy /= n;
            cz /= n;
            float size = 1.0f;
            for (int k = 0; k < n; ++k) size = std::max(size, std::max(std::fabs(v[k].x - cx), std::max(std::fabs(v[k].y - cy), std::fabs(v[k].z - cz))));
            float axl = cx, ayl = cy, azl = cz;
            {
                float best = -1.0f;
                for (int k = 0; k < n; ++k) {
                    const RSP::Vertex& a = v[k];
                    const RSP::Vertex& b = v[(k + 1) % n];
                    const float ex = (float)b.x - a.x, ey = (float)b.y - a.y, ez = (float)b.z - a.z;
                    const float len = ex * ex + ey * ey + ez * ez;
                    if ((best < 0.0f) || (len < best)) {
                        best = len;
                        axl = 0.5f * ((float)a.x + b.x);
                        ayl = 0.5f * ((float)a.y + b.y);
                        azl = 0.5f * ((float)a.z + b.z);
                    }
                }
            }
            hlslpp::float4 p = hlslpp::mul(hlslpp::float4(cx, cy, cz, 1.0f), model);
            hlslpp::float4 pa = hlslpp::mul(hlslpp::float4(axl, ayl, azl, 1.0f), model);
            float r = size * (float)hlslpp::length(model[0].xyz);
            r = std::max(r, 1e-3f);
            const uint32_t tex = state->rdp->texture.address & 0xFFFFFFu;
            const uint32_t ord = s_ord[tex]++;
            Face cur{ tex, (uint32_t)n, 0, ord, world, false, (float)p.x, (float)p.y, (float)p.z, 0, 0, 0, r, (float)pa.x, (float)pa.y, (float)pa.z, 0, 0, 0 };
            // A glint on a structure moves with the camera alone: last frame's face carried through last frame's camera into this one lands where it is
            // now. Its own velocity is zero right after a miss, so in a long camera sweep that prediction alone missed every frame (bursts of 10+).
            // Not across a rebase, whose root transform drops its folded shift.
            const uint64_t task = state->displayListCounter;
            const bool camPred = !world && (s_cam_task == task) && (s_cam_prev_task == s_prevTask) && (s_cam_jump_task != task) && (s_rebase_task != task);
            auto carry = [&](float x, float y, float z) {
                return hlslpp::mul(hlslpp::mul(hlslpp::float4(x, y, z, 1.0f), s_cam_world_from_view_prev), s_cam_view_from_world);
            };
            auto distTo = [&](const Face& f) {
                const float dx = f.x + f.vx - cur.x, dy = f.y + f.vy - cur.y, dz = f.z + f.vz - cur.z;
                const float ex = f.ax + f.avx - cur.ax, ey = f.ay + f.avy - cur.ay, ez = f.az + f.avz - cur.az;
                float d = std::min(std::sqrt(dx * dx + dy * dy + dz * dz), std::sqrt(ex * ex + ey * ey + ez * ez));
                if (camPred) {
                    const hlslpp::float4 c = carry(f.x, f.y, f.z);
                    const hlslpp::float4 ca = carry(f.ax, f.ay, f.az);
                    const float cx2 = (float)c.x - cur.x, cy2 = (float)c.y - cur.y, cz2 = (float)c.z - cur.z;
                    const float ax2 = (float)ca.x - cur.ax, ay2 = (float)ca.y - cur.ay, az2 = (float)ca.z - cur.az;
                    d = std::min(d, std::min(std::sqrt(cx2 * cx2 + cy2 * cy2 + cz2 * cz2), std::sqrt(ax2 * ax2 + ay2 * ay2 + az2 * az2)));
                }

                return d;
            };
            constexpr float MatchRadius = 1.5f;
            constexpr float SlotRadius = 3.0f;
            Face* best = nullptr;
            // Meshes draw their faces in a stable order, so the face in the same (texture, order) slot last frame wins when it is roughly where its motion predicts; nearest-neighbour alone lets adjacent faces steal each other's ids.
            auto slot = s_prevBySlot.find(((uint64_t)tex << 32) | ord);
            if (slot != s_prevBySlot.end()) {
                Face& f = s_prev[slot->second];
                if (!f.used && (f.n == (uint32_t)n) && (f.world == world) && (distTo(f) <= SlotRadius * std::max(r, f.r))) {
                    best = &f;
                }
            }
            if (best == nullptr) {
                float bestD = 0.0f;
                for (Face& f : s_prev) {
                    if (f.used || (f.tex != tex) || (f.n != (uint32_t)n) || (f.world != world)) continue;
                    const float d = distTo(f);
                    if ((d <= MatchRadius * std::max(r, f.r)) && ((best == nullptr) || (d < bestD))) {
                        best = &f;
                        bestD = d;
                    }
                }
            }
            if (best != nullptr) {
                best->used = true;
                cur.id = best->id;
                cur.vx = cur.x - best->x;
                cur.vy = cur.y - best->y;
                cur.vz = cur.z - best->z;
                cur.avx = cur.ax - best->ax;
                cur.avy = cur.ay - best->ay;
                cur.avz = cur.az - best->az;
            }
            else {
                cur.id = 0x30000000u | (s_next++ & 0x0FFFFFFFu);
                static const bool s_lg = rs64env::on("ROGUESQ_LOG_INTERP_PAIR", false);
                if (s_lg) {
                    float nd = -1.0f, nr = 0.0f;
                    int sameTex = 0, otherFrame = 0, used = 0;
                    for (const Face& f : s_prev) {
                        if ((f.tex != tex) || (f.n != (uint32_t)n)) continue;
                        sameTex++;
                        if (f.world != world) { otherFrame++; continue; }
                        if (f.used) used++;
                        const float dx = f.x + f.vx - cur.x, dy = f.y + f.vy - cur.y, dz = f.z + f.vz - cur.z;
                        const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
                        if ((nd < 0.0f) || (d < nd)) { nd = d; nr = std::max(r, f.r); }
                    }
                    static int s_nl = 0;
                    if ((++s_nl % 25) == 1) std::fprintf(stderr, "[baked-miss] tex=%06X n=%d world=%d cam=%d sameTex=%d otherFrame=%d usedCands=%d nearest/r=%.2f r=%.1f prev=%zu\n", tex, n, (int)world, (int)camPred, sameTex, otherFrame, used, (nd >= 0.0f) ? nd / nr : -1.0f, r, s_prev.size());
                }
            }
            if (s_cur.size() < 4096) s_cur.push_back(cur);
            return cur.id;
        }

        // ROGUESQ_LOG_INTERP_PAIR: draws made while the transform group is AUTO (no interpolation id), per draw site, summed over 60 frames.
        void f5_hud_probe(State* state, const char* tag, float cx, float cy, float w, float h) {
            static const bool s_on = rs64env::on("ROGUESQ_LOG_HUD_PROBE", false);
            if (!s_on) {
                return;
            }
            const uint64_t f = state->displayListCounter;
            if ((f < 600) || (f > 600 + 90 * 20) || ((f % 90) > 2)) {
                return;
            }
            std::fprintf(stderr, "[hud] f=%llu %s c=(%.1f,%.1f) sz=(%.1f,%.1f) tex=%06X mv=%08X\n", (unsigned long long)f, tag, cx, cy, w, h, state->rdp->texture.address & 0xFFFFFFu, s_mv_last_w1);
        }

        // Screen centre and size of the verts just loaded into the face slot.
        static void f5_hud_probe_slot(State* state, const char* tag, int base, int n) {
            static const bool s_on = rs64env::on("ROGUESQ_LOG_HUD_PROBE", false);
            if (!s_on) {
                return;
            }
            const auto &ps = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].drawData.posScreen;
            float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
            for (int k = 0; k < n; ++k) {
                const auto &p = ps[state->rsp->indices[base + k]];
                x0 = std::min(x0, (float)p[0]);
                x1 = std::max(x1, (float)p[0]);
                y0 = std::min(y0, (float)p[1]);
                y1 = std::max(y1, (float)p[1]);
            }
            f5_hud_probe(state, tag, 0.5f * (x0 + x1), 0.5f * (y0 + y1), x1 - x0, y1 - y0);
        }

        static void f5_count_auto(State* state, int site) {
            static const bool s_on = rs64env::on("ROGUESQ_LOG_INTERP_PAIR", false);
            if (!s_on) {
                return;
            }
            static const char* s_names[5] = { "tile_quad", "tile_grid", "sprite", "face", "?" };
            static uint32_t s_auto[5] = {}, s_all[5] = {};
            static uint64_t s_task = ~0ull;
            static uint32_t s_frames = 0;
            if (state->displayListCounter != s_task) {
                s_task = state->displayListCounter;
                if (++s_frames >= 60) {
                    std::fprintf(stderr, "[autodraw] %s=%u/%u %s=%u/%u %s=%u/%u %s=%u/%u lastMV=%08X\n", s_names[0], s_auto[0], s_all[0], s_names[1], s_auto[1], s_all[1], s_names[2], s_auto[2], s_all[2], s_names[3], s_auto[3], s_all[3], s_mv_last_w1);
                    std::memset(s_auto, 0, sizeof(s_auto));
                    std::memset(s_all, 0, sizeof(s_all));
                    s_frames = 0;
                }
            }
            const auto &grp = state->rsp->extended.modelMatrixIdStack[state->rsp->extended.modelMatrixIdStackSize - 1];
            s_all[site]++;
            if (grp.matrixId == G_EX_ID_AUTO) {
                s_auto[site]++;
            }
        }

        // ROGUESQ_LOG_INTERP_PAIR: do a node's face vertices (local space) change between frames? Split by zSource=PRIM (glows/shafts) vs normal faces.
        static void f5_probe_face_verts(State* state, const RSP::Vertex* v, int n, bool prim) {
            static const bool s_on = rs64env::on("ROGUESQ_LOG_INTERP_PAIR", false);
            if (!s_on) {
                return;
            }
            static std::unordered_map<uint64_t, uint64_t> s_prev, s_cur;
            static std::unordered_map<uint32_t, uint32_t> s_ord;
            static uint64_t s_task = ~0ull;
            static uint32_t s_stat[2][3] = {};
            if (state->displayListCounter != s_task) {
                if (s_stat[1][0] + s_stat[1][1] > 0) {
                    std::fprintf(stderr, "[facevtx] prim same=%u changed=%u new=%u | normal same=%u changed=%u new=%u\n", s_stat[1][0], s_stat[1][1], s_stat[1][2], s_stat[0][0], s_stat[0][1], s_stat[0][2]);
                }
                std::memset(s_stat, 0, sizeof(s_stat));
                s_prev.swap(s_cur);
                s_cur.clear();
                s_ord.clear();
                s_task = state->displayListCounter;
            }
            if (s_mv_candidate_id == 0) {
                return;
            }
            const uint32_t ord = s_ord[s_mv_candidate_id]++;
            const uint64_t key = ((uint64_t)s_mv_candidate_id << 32) | ((uint64_t)prim << 31) | ord;
            uint64_t h = 1469598103934665603ull;
            for (int k = 0; k < n; ++k) {
                h = (h ^ (uint16_t)v[k].x) * 1099511628211ull;
                h = (h ^ (uint16_t)v[k].y) * 1099511628211ull;
                h = (h ^ (uint16_t)v[k].z) * 1099511628211ull;
            }
            if (s_cur.size() < 65536) s_cur[key] = h;
            auto it = s_prev.find(key);
            s_stat[prim ? 1 : 0][(it == s_prev.end()) ? 2 : ((it->second == h) ? 0 : 1)]++;
        }

        // DL address of each 0xBD command -> the mesh face that emitted it (renderLitMeshFaceGroup hooks). Fixed-size, overwritten in place, so no locking or growth.
        static constexpr uint32_t F5_SPRITE_MAP_SIZE = 131072;
        static uint32_t s_sprite_map_addr[F5_SPRITE_MAP_SIZE] = {};
        static uint32_t s_sprite_map_face[F5_SPRITE_MAP_SIZE] = {};
        void f5_map_sprite_impl(uint32_t dlAddr, uint32_t face) {
            const uint32_t phys = dlAddr & 0x1FFFFFFFu;
            const uint32_t i = (phys >> 3) & (F5_SPRITE_MAP_SIZE - 1);
            s_sprite_map_face[i] = face;
            s_sprite_map_addr[i] = phys;
        }
        void f5_cable_submit_impl(uint32_t pool, uint32_t meshInstance, uint32_t stateWord) {
            const rs64cable::CableState s = rs64cable::CableState::fromWord(stateWord);
            if (rs64cable::isDrawnSlot(rs64cable::slotIndex(pool, meshInstance), s)) {
                s_cable_roles.onSubmit(rs64cable::sceneNodeOf(meshInstance), s);
            }
        }
        static uint32_t f5_lookup_sprite_face(uint32_t phys) {
            const uint32_t i = (phys >> 3) & (F5_SPRITE_MAP_SIZE - 1);
            return (s_sprite_map_addr[i] == phys) ? s_sprite_map_face[i] : 0u;
        }

        // The same lookup, clearing the entry so a later command at a reused DL address is not tagged with this face.
        static uint32_t f5_take_mapped_face(uint32_t phys) {
            const uint32_t i = (phys >> 3) & (F5_SPRITE_MAP_SIZE - 1);
            if (s_sprite_map_addr[i] != phys) {
                return 0u;
            }

            s_sprite_map_addr[i] = 0;
            return s_sprite_map_face[i];
        }

        // Id for a camera-facing quad from the face record the game built it from (buildOrientedFaceGeometry hook). The record holds the particle's world position at +8,
        // so it tracks through camera turns; a new generation when the face was not drawn last frame or lands far from its predicted spot (the pool slot was reused). 0 = no record, or one drawn twice this frame.
        static uint32_t f5_oriented_face_id(State* state, uint32_t face) {
            static const bool s_on = rs64env::on("ROGUESQ_F5_ORIENTED_FACE_ID", true);
            if (!s_on || (face < 0x80000000u))
            {
                return 0;
            }

            struct Entry { uint64_t task; uint32_t gen; float x, y, z, vx, vy, vz; };
            static std::unordered_map<uint32_t, Entry> s_faces;
            const uint64_t task = state->displayListCounter;
            const float x = (float)rd_be_s16(state->RDRAM, face + 0x8), y = (float)rd_be_s16(state->RDRAM, face + 0xA), z = (float)rd_be_s16(state->RDRAM, face + 0xC);

            // Face records come from fixed pools, but drop the ones not drawn lately if something keeps adding new ones.
            if (s_faces.size() > 8192) {
                for (auto it = s_faces.begin(); it != s_faces.end();) {
                    it = (it->second.task + 2 < task) ? s_faces.erase(it) : std::next(it);
                }
            }

            auto ins = s_faces.try_emplace(face, Entry{ task, 0, x, y, z, 0, 0, 0 });
            Entry& e = ins.first->second;
            if (!ins.second && (e.task == task))
            {
                return 0;
            }

            bool newGen = ins.second;
            if (!ins.second) {
                const float dx = x - (e.x + e.vx), dy = y - (e.y + e.vy), dz = z - (e.z + e.vz);
                const float speed = std::sqrt(e.vx * e.vx + e.vy * e.vy + e.vz * e.vz);

                // Live particles land within a few units of the prediction; a reused slot jumps hundreds to thousands (Sullust lava, explosion fire).
                constexpr float MinRespawnJump = 160.0f;
                const bool gap = (e.task + 1 != task);
                const bool jump = std::sqrt(dx * dx + dy * dy + dz * dz) > std::max(MinRespawnJump, 4.0f * speed);
                if (gap || jump) {
                    e.gen++;
                    newGen = true;
                }
            }

            e.vx = newGen ? 0.0f : (x - e.x);
            e.vy = newGen ? 0.0f : (y - e.y);
            e.vz = newGen ? 0.0f : (z - e.z);
            e.task = task;
            e.x = x;
            e.y = y;
            e.z = z;
            return 0xA0000000u | (((face * 0x9E3779B1u) ^ (e.gen * 0xC2B2AE35u)) & 0x0FFFFFFFu);
        }
        // Look up the id a hook stored for this ring address; 0 if none.
        static uint32_t f5_lookup_node_id(uint32_t w1) {
            const uint32_t off = w1 & 0x00FFFFFFu;
            if (f5_ring_buffer(off) < 0) return 0;
            const int buf = f5_ring_buffer(off);
            const int slot = f5_ring_slot(off);
            if (slot < 0) return 0;
            return s_node_map[buf][slot];
        }
        static uint32_t f5_lookup_node_alias(uint32_t w1) {
            const uint32_t off = w1 & 0x00FFFFFFu;
            const int buf = f5_ring_buffer(off);
            const int slot = f5_ring_slot(off);
            if ((buf < 0) || (slot < 0)) return 0;
            return s_node_alias[buf][slot];
        }

        // op_02's per-vertex RGBA buffer (declared in the internal header).
        thread_local uint32_t s_last_op02_colorbuf = 0, s_last_op02_colorcnt = 0;

        // Shared with rt64_gbi_f5_rdpstate.cpp (declared in the internal header).
        int s_ci4_tlut_recent = 0;
        uint32_t s_last_tlut_src = 0;
        int s_attrib_glyphs_frame = 0;
        int s_attrib_fills_frame = 0;
        int s_attrib_frame_idx = 0;
        int s_attrib_prev_glyphs = 0;
        thread_local int s_cart_pass = 0;

        // ------------------------------------------------------------ helpers
        static inline uint32_t f5_dl_off(State* state, const DisplayList* dl) {
            return (uint32_t)(reinterpret_cast<const uint8_t*>(dl) - state->fromRDRAM(0));
        }

        static inline bool f5_is_byte_ramp(uint32_t w) {
            const uint32_t b0 = (w >> 24) & 0xFF, b1 = (w >> 16) & 0xFF, b2 = (w >> 8) & 0xFF, b3 = w & 0xFF;
            return b1 == b0 + 1 && b2 == b0 + 2 && b3 == b0 + 3;
        }

        // ROGUESQ_DROP_PROBE: log dropped/no-op'd F5 commands (opcode + payload + a few following
        // words), deduped by opcode. If a particle/sprite batch command is being silently consumed,
        // it shows here with structured (non-filler) payload.
        static void drop_log(const char* who, DisplayList** dl) {
            static bool s_on = rs64env::on("ROGUESQ_DROP_PROBE", false);
            if (!s_on) return;
            const uint32_t w0 = (*dl)->w0, w1 = (*dl)->w1;
            const uint8_t op = (uint8_t)(w0 >> 24);
            static std::unordered_map<uint8_t, uint32_t> s_cnt;
            uint32_t& c = s_cnt[op]; ++c;
            if (c <= 3 || (c % 2000) == 0) {
                std::fprintf(stderr, "[drop %s] op=%02X cnt=%u w0=%08X w1=%08X next=[%08X %08X %08X %08X]\n",
                    who, op, c, w0, w1, (*dl)[1].w0, (*dl)[1].w1, (*dl)[2].w0, (*dl)[2].w1);
                std::fflush(stderr);
            }
        }
        void op_noop(State*, DisplayList** dl) { drop_log("noop", dl); }

        // Skip the 8-byte payload of a 16-byte command.
        void op_consume16(State*, DisplayList** dl) { drop_log("c16", dl); (*dl)++; }
        // Skip the 24-byte payload of a 32-byte command.
        void op_consume32(State*, DisplayList** dl) { (*dl) += 3; }

        // ------------------------------------------------ chunk flow (from the ucode, IMEM 0x1088..0x12F8)
        // The RSP fetches one 0x108-byte chunk at a time into DMEM 0x170 and starts executing at +8
        // (the first 8 bytes are the chunk header: next-chunk pointer, prev pointer). When the cursor
        // reaches +0x108, or on op B5/0x12, it fetches the chunk named by the header's first word and
        // continues at +8. 06 pushes {chunk, cursor} and fetches w1; 07 fetches w1 without pushing;
        // B8 pops (or ends the task when the stack is empty). B5's own w1 is never read.
        static GBIFunction s_inner[UCODE_MAP_SIZE];
        static constexpr int F5_MAX_DEPTH = 64;
        static uint32_t s_task_faces = 0;
        // VR: a task under this many 3D faces is a 2D screen (menu, boot screen). The mode changes only after 10 tasks in a row on the other side,
        // so a screen whose small models hover around the line (SELECT GAME) does not flip between the virtual screen and the 3D view.
        static constexpr uint32_t kScreenFaces = 64;
        static constexpr uint32_t kScreenSwitchTasks = 10;
        static bool s_screen_mode = false;
        static uint32_t s_screen_run = 0;
        // True once the game sent G_SETPRIMDEPTH (0xEE) for the current zSource=PRIM state (the sky
        // pins itself to 0x7FBE this way). Cleared when a 0xB9 turns zSource off. Effect meshes set
        // zSource=PRIM without an 0xEE and rely on the synthesized per-face depth instead.
        static bool s_prim_depth_from_game = false;
        static uint32_t s_task_budget_trip = 0;
        static uint32_t s_task_tiles = 0;
        static uint32_t s_task_maxchain = 0;
        static void f5_ensure_viewport(State* state);
        // Above the N64's 8 MB (the recomp heap does use 0x71E000; hardware never sees this range; RT64's
        // segmented mask allows 16 MB and the host buffer is 512 MB).
        // Display list chunks can also live in host RAM, up to where the 24-bit addresses reach.
        static constexpr uint32_t F5_CHUNK_RAM_END = 0x01000000u;
        static constexpr uint32_t F5_VTX_SCRATCH = 0x00A00000u;   // 256 x 16 bytes
        static constexpr uint32_t F5_VP_SCRATCH  = 0x00A01000u;
        static constexpr uint32_t F5_FACE_SLOT   = 200;           // temp slots for per-face UVs

        // Camera-space translations the game's N64 matrices can't hold (|t| >= 128), written by the convertMat3x4ToN64Mtx hook: 16 bytes per
        // slot by matrix address (address, x, y, z floats). The game packs t * 2^24, so the matrix holds t * 256, clamped to +-127 * 256.
        static constexpr uint32_t F5_FAR_MTX_TABLE = 0x00A4C000u;
        static constexpr uint32_t F5_FAR_MTX_SLOTS = 0x1000u;

        // A slot applies only while the loaded modelview still holds its clamped translation: other matrix builders reuse the address and never clear it.
        static bool f5_far_modelview(const uint8_t* ram, uint32_t addr, hlslpp::float4x4& m) {
            const uint32_t slot = F5_FAR_MTX_TABLE + ((addr >> 6) & (F5_FAR_MTX_SLOTS - 1)) * 16;
            if (rd_be_u32(ram, slot) != (0x80000000u | addr)) return false;
            m = reinterpret_cast<const FixedMatrix*>(ram + addr)->toMatrix4x4();
            float t[3];
            for (int i = 0; i < 3; ++i) {
                const uint32_t bits = rd_be_u32(ram, slot + 4 + 4 * i);
                std::memcpy(&t[i], &bits, sizeof(float));
                if (std::fabs((float)m[3][i] - std::clamp(t[i], -127.0f, 127.0f) * 256.0f) > 0.01f) return false;
            }
            for (int i = 0; i < 3; ++i) {
                m[3][i] = t[i] * 256.0f;
            }
            return true;
        }

        struct F5Vp { int16_t vscale[4]; int16_t vtrans[4]; };   // RT64 reads halfword-swapped words
        static uint32_t s_chunk_base[F5_MAX_DEPTH];   // RDRAM offset of the chunk each level executes
        static uint64_t s_chunk_counter = ~0ull;
        static inline uint32_t f5_depth(State* state) { return (uint32_t)state->returnAddressStack.size(); }

        static inline uint32_t f5_rd32(State* state, uint32_t off) {
            const uint8_t* ram = state->RDRAM;
            return ((uint32_t)ram[off ^ 3] << 24) | ((uint32_t)ram[(off + 1) ^ 3] << 16) | ((uint32_t)ram[(off + 2) ^ 3] << 8) | ram[(off + 3) ^ 3];
        }

        // Fetch `chunk` at this level: execution continues at chunk + 8.
        static constexpr int F5_CHAIN_MAX = 256;
        static uint32_t s_chain[F5_MAX_DEPTH][F5_CHAIN_MAX];
        static uint32_t s_chain_len[F5_MAX_DEPTH];
        static uint32_t s_task_entries = 0;   // calls + branches + next-links this task (hw: a few hundred)
        // Ring of the last chunk transitions this task (printed at a budget trip; compare with the offline walk).
        struct F5Hop { uint32_t from, to, w0, w1; uint8_t depth; };
        static F5Hop s_hops[4096]; static uint32_t s_hop_n = 0;
        static void f5_enter_chunk(State* state, DisplayList** dl, uint32_t chunk) {
            ++s_task_entries;
            const uint32_t d = f5_depth(state);
            { F5Hop& h = s_hops[s_hop_n++ & 4095]; h.from = (d < (uint32_t)F5_MAX_DEPTH) ? s_chunk_base[d] : 0; h.to = chunk; h.depth = (uint8_t)d;
              h.w0 = f5_rd32(state, chunk + 8); h.w1 = f5_rd32(state, chunk + 12); }
            if (d < (uint32_t)F5_MAX_DEPTH) { s_chunk_base[d] = chunk; s_chain_len[d] = 0; }
            *dl = reinterpret_cast<DisplayList*>(state->fromRDRAM(chunk + 8)) - 1;
        }

        // Continue in the chunk named by the current chunk's header (B5 / end of chunk).
        static uint32_t s_chunk_hops = 0;   // per task; a cycle through recycled chunks would never end
        // A next-link chain revisiting one of its own chunks is a cycle through recycled memory.
        static inline bool f5_chunk_revisit(uint32_t depth, uint32_t chunk) {
            if (depth >= (uint32_t)F5_MAX_DEPTH) return false;
            uint32_t& n = s_chain_len[depth];
            for (uint32_t i = 0; i < n; ++i) if (s_chain[depth][i] == chunk) return true;
            if (n < (uint32_t)F5_CHAIN_MAX) { s_chain[depth][n++] = chunk; if (n > s_task_maxchain) s_task_maxchain = n; }
            return false;
        }
        static void f5_next_chunk(State* state, DisplayList** dl) {
            const uint32_t d = f5_depth(state);
            const uint32_t base = (d < (uint32_t)F5_MAX_DEPTH) ? s_chunk_base[d] : 0;
            const uint32_t next = base ? f5_rd32(state, base) : 0;
            const uint32_t target = next & 0x00FFFFFFu;
            // The allocated chunk list is doubly linked: the next chunk's prev word must point back here.
            // A stale call into a recycled chunk otherwise walks the whole free list (thousands of garbage faces).
            const bool fwdValid = (next >> 24) == 0x80u && target != 0 && target + 0x108u <= F5_CHUNK_RAM_END;
            const bool backLinked = fwdValid && f5_rd32(state, target + 4) == (0x80000000u | base);
            const bool linked = backLinked;
            // ROGUESQ_F5_LINK_PROBE: log the forward-valid-but-back-link-mismatch case (the overlay-drop signature).
            { static const bool s_lp = rs64env::on("ROGUESQ_F5_LINK_PROBE", false); static int s_lpn = 0;
              if (s_lp && fwdValid && !backLinked && ++s_lpn <= 24) {
                  std::fprintf(stderr, "[f5-link] fwd-valid but bad back-link: base=%06X target=%06X prev=%08X (want %08X)\n",
                      base, target, f5_rd32(state, target + 4), 0x80000000u | base); std::fflush(stderr); } }
            // Backstop for a stale call into a recycled chunk walking the (also doubly linked) free list.
            // Cap = F5_CHAIN_MAX, the window f5_chunk_revisit can still detect a cycle in. A dense frame
            // legitimately chains ~84 chunks (LucasArts flyover, 359 tiles / 1597 faces); the old cap of 64
            // truncated those lists mid-frame and dropped a contiguous block of terrain.
            static const uint32_t s_chain_cap = uint32_t(rs64env::integer("ROGUESQ_F5_CHAIN_CAP", F5_CHAIN_MAX));
            const bool tooLong = d < (uint32_t)F5_MAX_DEPTH && s_chain_len[d] >= s_chain_cap;
            if (!linked || tooLong || target == base || ++s_chunk_hops > 4096u || f5_chunk_revisit(d, target)) {
                static int s_n = 0;
                if (gbi_log_enabled() && ++s_n <= 8) {
                    std::fprintf(stderr, "[gbi-f5] chunk %06X has no next (%08X); ending list\n", base, next);
                    std::fflush(stderr);
                }
                GBI_F3D::endDl(state, dl);
                return;
            }
            const uint32_t keep = (d < (uint32_t)F5_MAX_DEPTH) ? s_chain_len[d] : 0;
            f5_enter_chunk(state, dl, target);
            if (d < (uint32_t)F5_MAX_DEPTH) s_chain_len[d] = keep;   // a next-link continues the chain
        }

        // The task's first command is the root chunk header itself (RT64 starts AT data_ptr).
        void op_80_header(State* state, DisplayList** dl) {
            const uint32_t d = f5_depth(state);
            if (d < (uint32_t)F5_MAX_DEPTH) s_chunk_base[d] = f5_dl_off(state, *dl);
        }

        static bool f5_ran_off_chunk(State* state, const DisplayList* dl) {
            static bool s_on = rs64env::on("ROGUESQ_F5_CHUNK_BOUND", true);
            if (!s_on) return false;
            const uint32_t off = f5_dl_off(state, dl);
            if (state->displayListCounter != s_chunk_counter) {   // new task: root chunk starts here
                s_chunk_counter = state->displayListCounter;
                g_f5_task_hops = s_chunk_hops; g_f5_task_faces = s_task_faces;

                // Cutscenes stay in the 3D view from their first frame: the N64 logo draws few faces before its explosion.
                // The menu tree and results are 2D even with models on them (SELECT GAME, the medal); SELECT LEVEL is 3D.
                // Cutscenes and the front end's screen come from the game's state, so they switch at once; only the face count waits.
                const bool cutscene = (g_active_overlay == 2);
                const int menuView = cutscene ? -1 : rs64_vr_menu_tree();
                const bool task2D = (menuView >= 0) ? (menuView == 1) : (!cutscene && (s_task_faces < kScreenFaces));

                if ((cutscene || (menuView >= 0)) && (task2D != s_screen_mode)) {
                    s_screen_run = kScreenSwitchTasks;
                }

                if (task2D == s_screen_mode) {
                    s_screen_run = 0;
                }
                else if (++s_screen_run >= kScreenSwitchTasks) {
                    s_screen_mode = task2D;
                    s_screen_run = 0;

                    if (rs64vr::logEnabled()) {
                        std::fprintf(stderr, "[vr] %s at task %llu (%u faces)\n", task2D ? "virtual screen" : "3D view", (unsigned long long)s_chunk_counter, s_task_faces);
                    }
                }

                // ROGUESQ_LOG_GFX_TASK: one line per finished F5 task (faces/entries/hops + whether a
                // budget cap ended it) to correlate object flicker with dropped geometry.
                { static bool s_tl = rs64env::on("ROGUESQ_LOG_GFX_TASK", false);
                  if (s_tl) { std::fprintf(stderr, "[f5-task] done before #%llu: faces=%u entries=%u hops=%u budget_trip=%u tiles=%u maxchain=%u\n",
                      (unsigned long long)s_chunk_counter, s_task_faces, s_task_entries, s_chunk_hops, s_task_budget_trip, s_task_tiles, s_task_maxchain); std::fflush(stderr); } }
                s_task_budget_trip = 0; s_task_tiles = 0; s_task_maxchain = 0;
                s_chunk_hops = 0; s_task_faces = 0; s_task_entries = 0; s_hop_n = 0;
                std::memset(s_chunk_base, 0, sizeof(s_chunk_base));
                std::memset(s_chain_len, 0, sizeof(s_chain_len));
                s_chunk_base[0] = off;
                return false;
            }
            const uint32_t d = f5_depth(state);
            return d < (uint32_t)F5_MAX_DEPTH && s_chunk_base[d] != 0 && off >= s_chunk_base[d] + 0x108u;
        }
        // HOB mesh registry: per-mesh DL chunk -> mesh index, meshdef1 -> mesh index, and per-mesh caster flags. Mesh lights are F1 Lights-tab presets keyed by names.
        struct F5MeshRegistry {
            std::unordered_map<uint32_t, uint32_t> chunkMesh, md1Mesh;
            std::vector<std::string> names;
            std::vector<uint8_t> noCast;
            // Flying craft (rs64lights::movingCraft): kept out of shadow history.
            std::vector<uint8_t> craft;
            // Per mesh: its meshdef, and whether its chunk heads currently fail the ownership check (f5_mesh_registry).
            std::vector<uint32_t> md;
            std::vector<uint8_t> stale;
            // Per mesh: whether an emissive light preset names it, as of emissiveGen (State::rs64EmissiveGeneration).
            std::vector<uint8_t> emissive;
            std::vector<uint32_t> emissiveGen;
            uint64_t sig = 0;
            uint64_t task = ~0ull;
        };
        static F5MeshRegistry s_mesh_registry;
        // ROGUESQ_LOG_MESH_ID=1: classify each face command as inside a model's precompiled per-mesh DL (HOB meshdef1 +0x3C/+0x40, reached by a 0x06 call) or emitted inline, and whether a scene-node modelview is active.
        struct F5MeshProbe {
            std::unordered_map<uint32_t, uint64_t> inlineByMesh;
            std::unordered_map<uint64_t, uint64_t> unresolved;
            uint64_t cls[4][4] = {};
            std::unordered_map<uint32_t, uint64_t> cutoutByMesh, cutoutModes;
            uint64_t task = ~0ull;
            uint32_t lastMv = 0;
            uint32_t tasks = 0;
            uint64_t mesh = 0, meshNode = 0, terrain = 0, sprite = 0, other = 0, otherNode = 0, vtxMesh = 0, vtxInline = 0, calls = 0, callsMesh = 0, frameMeshSum = 0, frameMeshMax = 0;
            std::unordered_set<uint32_t> frameMeshes, runMeshes;
            std::unordered_set<uint32_t> tileH;
            std::unordered_map<uint64_t, uint32_t> tileAt;
            uint64_t tileSame = 0, tileDiff = 0;
            uint32_t hMin = ~0u, hMax = 0;
        };
        static F5MeshProbe s_mesh_probe;
        static bool f5_vaddr_ok(uint32_t a, uint32_t n) {
            return (a >= 0x80000000u) && ((a & 0x00FFFFFFu) + n <= 0x800000u);
        }
        // Also host RAM above the game's 8 MB (relocated co-op blocks, host tables), as far as the 24-bit reads reach.
        static bool f5_host_vaddr_ok(uint32_t a, uint32_t n) {
            return (a >= 0x80000000u) && ((a & 0x00FFFFFFu) + n <= 0x1000000u);
        }
        static void f5_mesh_registry_rebuild(const uint8_t* ram, F5MeshRegistry& p) {
            p.chunkMesh.clear();
            p.md1Mesh.clear();
            p.names.clear();
            p.noCast.clear();
            p.craft.clear();
            p.md.clear();
            p.stale.clear();
            p.emissive.clear();
            p.emissiveGen.clear();
            for (uint32_t b = 0; b < 25; ++b) {
                uint32_t idx = rd_be_u16(ram, 0x801394B0u + b * 2);
                for (int hops = 0; (idx != 0xFFFFu) && (hops < 1024); ++hops) {
                    const uint32_t e = 0x80139020u + idx * 12u;
                    const uint32_t obj = rd_be_u32(ram, e + 4);
                    idx = rd_be_u16(ram, e);
                    if (!f5_vaddr_ok(obj, 0x74)) continue;
                    char hobName[17] = {};
                    for (int i = 0; i < 16; ++i) hobName[i] = (char)ram[((obj & 0x00FFFFFFu) + i) ^ 3];
                    const uint32_t nodeList = rd_be_u32(ram, obj + 0x14);
                    const char* name = rs64lights::meshKeyName(hobName, f5_vaddr_ok(nodeList, 2) ? rd_be_u16(ram, nodeList) : 0);
                    for (uint32_t si = 0; si < 4; ++si) {
                        const uint32_t t = rd_be_u32(ram, obj + 0x18 + si * 4);
                        if (!f5_vaddr_ok(t, 8)) continue;
                        const uint32_t cnt = rd_be_u16(ram, t);
                        if ((cnt == 0) || (cnt > 128)) continue;
                        uint32_t a = t + 4;
                        for (uint32_t part = 0; part < cnt; ++part) {
                            for (uint32_t j = 0; (j < 64) && f5_vaddr_ok(a, 4); ++j) {
                                const uint32_t md = rd_be_u32(ram, a);
                                a += 4;
                                if (md == 0) break;
                                if (!f5_vaddr_ok(md, 0x60)) continue;
                                const uint32_t meshIdx = (uint32_t)p.names.size();
                                char key[64];
                                std::snprintf(key, sizeof key, "%s#s%u.p%u.%u", name, si, part, j);
                                p.names.emplace_back(key);
                                p.noCast.push_back(rs64lights::laserBolt(key) ? 1 : (rs64lights::cutoutDenied(key) ? 2 : 0));
                                p.craft.push_back(rs64lights::movingCraft(key) ? 1 : 0);
                                p.md.push_back(md);
                                p.stale.push_back(0);
                                p.md1Mesh.emplace(md, meshIdx);
                            }
                        }
                    }
                }
            }
            if (rs64lights::config().log) {
                std::string objs;
                std::string last;
                for (const std::string& k : p.names) {
                    const std::string base = k.substr(0, k.find('#'));
                    if (base != last) {
                        objs += base + " ";
                        last = base;
                    }
                }
                std::fprintf(stderr, "[rt-lights] mesh registry: %zu meshes, objects: %s\n", p.names.size(), objs.c_str());
            }
        }
        static F5MeshRegistry& f5_mesh_registry(State* state) {
            F5MeshRegistry& r = s_mesh_registry;
            if (state->displayListCounter == r.task) {
                return r;
            }
            r.task = state->displayListCounter;
            const uint8_t* ram = state->RDRAM;
            uint64_t sig = 1469598103934665603ull;
            for (uint32_t i = 0; i < 50 + 12 * 128; ++i) {
                const uint32_t a = (i < 50) ? (0x1394B0u + i) : (0x139020u + i - 50);
                sig = (sig ^ ram[a ^ 3]) * 1099511628211ull;
            }
            const bool rebuilt = (sig != r.sig);
            if (rebuilt) {
                r.sig = sig;
                f5_mesh_registry_rebuild(ram, r);
            }

            // DL chunk memory is recycled without the HOB table changing, so chains are walked from the current heads every task (a hangar prop in a chunk the Y-wing had owned took its exhaust lights).
            r.chunkMesh.clear();
            for (uint32_t i = 0; i < (uint32_t)r.md.size(); ++i) {
                for (uint32_t off : { 0x3Cu, 0x40u }) {
                    uint32_t c = rd_be_u32(ram, r.md[i] + off);
                    for (int k = 0; (k < 64) && f5_host_vaddr_ok(c, 0x108); ++k) {
                        r.chunkMesh.emplace(c & 0x00FFFFFFu, i);
                        const uint32_t nx = rd_be_u32(ram, c);
                        if (!f5_host_vaddr_ok(nx, 0x108) || (rd_be_u32(ram, nx + 4) != (0x80000000u | (c & 0x00FFFFFFu)))) break;
                        c = nx;
                    }
                }
            }

            static const bool s_lg = rs64env::on("ROGUESQ_LOG_MESH_ID", false);
            if (rebuilt && s_lg) {
                std::fprintf(stderr, "[mesh-id] HOB table changed: %zu meshes, %zu DL chunks mapped\n", r.names.size(), r.chunkMesh.size());
            }
            // A real chain head has back-link 0 (+0x3C) or links into the mesh's own chain (+0x40). Meshes the game builds on the fly (r_pow, debris1)
            // keep head pointers into DL memory other models reuse, so their registered chunks are someone else's; checked each frame, as memory moves on.
            for (size_t i = 0; i < r.md.size(); ++i) {
                const uint32_t a = rd_be_u32(ram, r.md[i] + 0x3C);
                const uint32_t b = rd_be_u32(ram, r.md[i] + 0x40);
                const uint32_t backA = f5_vaddr_ok(a, 8) ? rd_be_u32(ram, a + 4) : 0u;
                const uint32_t backB = f5_vaddr_ok(b, 8) ? rd_be_u32(ram, b + 4) : 0u;
                const auto own = r.chunkMesh.find(backB & 0x00FFFFFFu);
                r.stale[i] = (backA != 0) || ((backB != 0) && ((own == r.chunkMesh.end()) || (own->second != i)));
            }
            return r;
        }
        // Level sun: light list head at 0x80138D24 (first type-1 record, dir +0x18, colour +0x24), view rotation at 0x80138D4C.
        static void f5_capture_sun(State* state) {
            const uint8_t* ram = state->RDRAM;
            auto rdf = [ram](uint32_t a) {
                union { uint32_t u; float f; } c;
                c.u = rd_be_u32(ram, a);
                return c.f;
            };
            rs64lights::Sun sun;
            uint32_t rec = rd_be_u32(ram, 0x80138D24u);
            for (int i = 0; (i < 8) && f5_vaddr_ok(rec, 0x58); ++i) {
                if (ram[((rec & 0x00FFFFFFu) + 8) ^ 3] == 1) {
                    const float Lrec[3] = { rdf(rec + 0x18), rdf(rec + 0x1C), rdf(rec + 0x20) };
                    float L[3];
                    rs64lights::levelSunWorld(Lrec, L);
                    float R[9];
                    for (int k = 0; k < 9; ++k) {
                        R[k] = rdf(0x80138D4Cu + 4 * k);
                    }
                    sun.valid = rs64lights::sunCameraDir(L, R, sun.dir, std::tan(rs64lights::config().sunMinElevationDeg * 3.14159265f / 180.0f));
                    sun.levelWorld = true;
                    memcpy(sun.world, L, sizeof(L));
                    sun.color[0] = rdf(rec + 0x24);
                    sun.color[1] = rdf(rec + 0x28);
                    sun.color[2] = rdf(rec + 0x2C);
                    break;
                }
                rec = rd_be_u32(ram, rec);
            }
            // The briefing room and the hangar have no game light and an unrotated menu camera: use authored lights.
            const uint32_t missionRoot = rd_be_u32(ram, 0x80138D20u);
            const rs64lights::MenuScene menu = rs64lights::menuScene(missionRoot, rd_be_u32(ram, 0x800CE730u), ram[0xCE734u ^ 3], rd_be_u16(ram, 0x800CFF50u), rs64lights::activeOverlay().load(std::memory_order_relaxed) == 1);
            // The pause menu builds its own scene (root and light list) over the held mission view and leaves the level's list head cleared for the rest of the mission: keep the level's last sun.
            static rs64lights::Sun s_mission_sun;
            static uint32_t s_mission_level = UINT32_MAX;
            const uint32_t level = rd_be_u32(ram, 0x80130B70u);
            const bool inMission = (ram[0x130B17u ^ 3] != 0);

            if (sun.valid && sun.levelWorld) {
                s_mission_sun = sun;
                s_mission_level = level;
            }
            else if (rs64lights::keepMissionSun(sun.valid, missionRoot, inMission, menu, level == s_mission_level)) {
                sun = s_mission_sun;
            }

            if (rs64lights::introScene(sun.valid, missionRoot, menu)) {
                static const float identity[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
                sun.valid = rs64lights::sunCameraDir(rs64lights::menuSunDir(), identity, sun.dir);
                sun.color[0] = sun.color[1] = sun.color[2] = 1.0f;
                sun.worldAuthored = true;
            }
            if (menu != rs64lights::MenuSceneNone) {
                static const float identity[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
                sun.valid = rs64lights::sunCameraDir((menu == rs64lights::MenuSceneHangar) ? rs64lights::hangarSunDir() : rs64lights::menuSunDir(), identity, sun.dir);
                sun.color[0] = sun.color[1] = sun.color[2] = 1.0f;
                Workload& wl = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor];
                if (menu == rs64lights::MenuSceneHangar) {
                    sun.fromModel = true;
                    wl.rs64PresetScene = PresetLights::Hangar;
                }
                // The briefing room's hologram and table-ring lights are light presets (the built-in src/video/default_lights.json, level -3); the preview image's glow
                // follows the image, so it stays here.
                if (rs64lights::config().enabled && (menu == rs64lights::MenuSceneMissionSelect)) {
                    auto& lights = wl.rs64Lights;
                    wl.rs64PresetScene = PresetLights::BriefingRoom;
                    rs64lights::MenuImageGlow& glow = rs64lights::menuImageGlow();
                    rs64lights::Candidate image;
                    if (rs64lights::menuImageLight(glow, rs64lights::menuHoloPos(), rs64lights::MenuHoloRadius, rs64lights::config().menuImageGain, rs64lights::MenuHoloFalloff, image)) {
                        lights.push_back(image);
                    }
                    glow = rs64lights::MenuImageGlow{};
                    glow.active = true;
                }
                else {
                    rs64lights::menuImageGlow().active = false;
                }
            }
            else {
                rs64lights::menuImageGlow().active = false;
            }
            state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64Sun = sun;
        }
        // HMP map (descriptor 0x80136DC0) for terrain shadow casters; re-snapshotted when the tile-index array, table or size changes.
        static std::shared_ptr<const rs64lights::TerrainMap> s_terrain_map;
        static uint64_t s_terrain_hash = 0;
        static uint64_t s_terrain_version = 0;
        static uint32_t s_terrain_tab = 0;

        // Terrain renderer (rs64_static_terrain_mode): 1 = the whole HMP map in one GPU pass, 0 = the game's own terrain, 2 = per-record cells (validation).
        // Where each one's code lives: RS64 docs/engine/rendering-and-ray-tracing.md#terrain-renderers.
        static int f5_static_terrain_mode() {
            return rs64_static_terrain_mode();
        }

        static bool f5_static_terrain_enabled() {
            return f5_static_terrain_mode() != 0;
        }

        static float rd_be_f32(const uint8_t* ram, uint32_t vaddr) {
            const uint32_t u = rd_be_u32(ram, vaddr);
            float f;
            std::memcpy(&f, &u, sizeof f);
            return f;
        }
        static void f5_read_terrain_light(const uint8_t* ram, uint32_t L, rs64lights::TerrainLight& t) {
            for (int i = 0; i < 3; ++i) {
                t.rgb[i] = rd_be_f32(ram, L + i * 4);
                t.pos[i] = rd_be_f32(ram, L + 0x10 + i * 4);
            }
            t.radius = rd_be_f32(ram, L + 0x1C);
            t.box = ram[((L + 0xE) & 0x00FFFFFFu) ^ 3] != 0;
        }

        // The level's point lights: the HMP light list ([[0x80136FC4] + 0x20]: count, then 0x20-byte records from +0xC, type byte +0xC, 1 = point).
        struct F5HmpLights {
            uint32_t first = 0;
            uint32_t end = 0;
        };

        static F5HmpLights f5_hmp_lights(const uint8_t* ram) {
            F5HmpLights r;
            const uint32_t hdr = rd_be_u32(ram, 0x80136FC4u);

            if (!f5_vaddr_ok(hdr, 0x24))
            {
                return r;
            }

            const uint32_t list = rd_be_u32(ram, hdr + 0x20);

            if (!f5_vaddr_ok(list, 4))
            {
                return r;
            }

            const uint32_t count = rd_be_u32(ram, list);

            if ((count == 0) || (count > 4096) || !f5_vaddr_ok(list + 0xC, count * 0x20))
            {
                return r;
            }

            r.first = list + 0xC;
            r.end = r.first + count * 0x20;
            return r;
        }

        // Which cells each point light reaches, as load_level_hmp links them (scaleObjectPosToGridUnits 0x8004B1E4, on the light's already-halved values):
        // cells within the radius box, kept when the light is a box light or within the radius of the cell's height span. The game later unlinks lamps
        // far from the player (the link pool is shared), which would make them pop on at a distance, so the port links every one itself.
        static void f5_hmp_light_cells(const uint8_t* ram, const F5HmpLights& hl, uint32_t W, uint32_t H, std::vector<std::vector<uint32_t>>& cells) {
            const uint32_t D = 0x80136DC0u;
            const uint32_t map = rd_be_u32(ram, D), tiles = rd_be_u32(ram, D + 4);
            const float hscale = rd_be_f32(ram, D + 0x10) * (1.0f / 256.0f) * 0.5f;

            cells.assign(size_t(W) * H, {});

            if (!f5_vaddr_ok(map, W * H * 2) || !f5_vaddr_ok(tiles, 30))
            {
                return;
            }

            for (uint32_t L = hl.first; L < hl.end; L += 0x20) {
                if (ram[((L + 0xC) & 0x00FFFFFFu) ^ 3] != 1) {
                    continue;
                }

                const float x = rd_be_f32(ram, L + 0x10), y = rd_be_f32(ram, L + 0x14), z = rd_be_f32(ram, L + 0x18), r = rd_be_f32(ram, L + 0x1C);
                const bool box = ram[((L + 0xE) & 0x00FFFFFFu) ^ 3] != 0;
                const int32_t row0 = std::max(0, (int32_t)(z - r)), row1 = std::min((int32_t)H - 1, (int32_t)(z + r));
                const int32_t col0 = std::max(0, (int32_t)(x - r)), col1 = std::min((int32_t)W - 1, (int32_t)(x + r));

                for (int32_t row = row0; row <= row1; ++row) {
                    for (int32_t col = col0; col <= col1; ++col) {
                        const uint32_t tile = tiles + (rd_be_u16(ram, map + uint32_t(row * W + col) * 2) & 0x1FFFu) * 30;

                        if (!f5_vaddr_ok(tile, 30))
                        {
                            continue;
                        }

                        float dz = z - (float)row;
                        float dx = x - (float)col;

                        if (dz > 0.0f) {
                            dz -= 1.0f;
                        }

                        if (dx > 0.0f) {
                            dx -= 1.0f;
                        }

                        float dy = (float)(int8_t)ram[((tile + 3) & 0x00FFFFFFu) ^ 3] * hscale - y;

                        if (dy < 0.0f) {
                            dy = std::max(0.0f, y - (float)(int8_t)ram[((tile + 4) & 0x00FFFFFFu) ^ 3] * hscale);
                        }

                        if (box || ((dx * dx + dy * dy + dz * dz) < (r * r))) {
                            cells[size_t(row) * W + col].push_back(L);
                        }
                    }
                }
            }
        }

        // The cell's lights for the terrain lighting (at most 9, as mapCellGeometryToGridSpace 0x8004AA94): its HMP point lights, then the other type-2
        // links of the cell in the link table at 0x80136FCC (index map at descriptor +8).
        static size_t f5_terrain_cell_lights(const uint8_t* ram, uint32_t W, uint32_t col, uint32_t row, const F5HmpLights& hl, const std::vector<uint32_t>* hmp, rs64lights::TerrainLight out[9]) {
            size_t n = 0;

            if (hmp != nullptr) {
                for (uint32_t L : *hmp) {
                    if (n == 9) {
                        break;
                    }

                    f5_read_terrain_light(ram, L, out[n++]);
                }
            }

            const uint32_t D = 0x80136DC0u;
            const uint32_t lightIdx = rd_be_u32(ram, D + 8), links = rd_be_u32(ram, 0x80136FCCu);

            if (!f5_vaddr_ok(lightIdx, (row * W + col + 1) * 2) || !f5_vaddr_ok(links, 12))
            {
                return n;
            }

            uint32_t v = rd_be_u16(ram, lightIdx + (row * W + col) * 2);

            if (v == 0xFFFFu)
            {
                return n;
            }

            v = rd_be_u16(ram, links + (v & 0x7FFFu) * 12 + 2);

            for (int hops = 0; (v != 0xFFFFu) && (n < 9) && (hops < 4096); ++hops) {
                const uint32_t e = links + v * 12;

                if (!f5_vaddr_ok(e, 12)) {
                    break;
                }

                const uint32_t L = rd_be_u32(ram, e + 8);
                const bool listed = (L >= hl.first) && (L < hl.end);

                if ((rd_be_u16(ram, e + 4) == 2) && !listed && f5_vaddr_ok(L, 0x20)) {
                    f5_read_terrain_light(ram, L, out[n++]);
                }

                v = rd_be_u16(ram, e + 2);
            }

            return n;
        }
        // The ported colours of cells [x0, x1] x [z0, z1] (all by default); the rest keep theirs.
        static void f5_terrain_colors(const uint8_t* ram, rs64lights::TerrainMap& m, uint32_t x0 = 0, uint32_t z0 = 0, uint32_t x1 = UINT32_MAX, uint32_t z1 = UINT32_MAX) {
            const uint32_t D = 0x80136DC0u;
            const uint32_t sun = rd_be_u32(ram, D + 0x48);
            rs64lights::TerrainShade s;
            s.cellScale = rd_be_f32(ram, D + 0x10);
            for (int i = 0; i < 3; ++i) {
                s.ambient[i] = rd_be_f32(ram, D + 0x3C + i * 4);
                if (f5_vaddr_ok(sun, 0x1C)) {
                    s.sunRgb[i] = rd_be_f32(ram, sun + i * 4);
                    s.sunDir[i] = rd_be_f32(ram, sun + 0x10 + i * 4);
                }
            }
            m.shade = s;
            if (m.colors.size() != size_t(m.width) * m.height * 75) {
                m.colors.assign(size_t(m.width) * m.height * 75, 0);
            }
            const F5HmpLights hl = f5_hmp_lights(ram);
            std::vector<std::vector<uint32_t>> hmpCells;

            f5_hmp_light_cells(ram, hl, m.width, m.height, hmpCells);

            for (uint32_t row = z0; row <= std::min(z1, m.height - 1); ++row) {
                for (uint32_t col = x0; col <= std::min(x1, m.width - 1); ++col) {
                    const size_t c = size_t(row) * m.width + col;
                    rs64lights::TerrainLight lights[9];
                    const size_t n = f5_terrain_cell_lights(ram, m.width, col, row, hl, (c < hmpCells.size()) ? &hmpCells[c] : nullptr, lights);

                    rs64lights::terrainCellColors(m, col, row, s, lights, n, &m.colors[c * 75]);
                }
            }
        }
        // Re-snapshots the HMP map when it changed; false while no valid map is loaded.
        static bool f5_refresh_terrain_map(State* state) {
            // The capture and the first terrain record both ask in one task, whose RDRAM is a fixed snapshot: scan and hash the map once.
            static uint64_t s_refresh_task = ~0ull;
            static bool s_refresh_ok = false;
            if (state->displayListCounter == s_refresh_task) {
                return s_refresh_ok;
            }
            s_refresh_task = state->displayListCounter;
            s_refresh_ok = false;
            const uint8_t* ram = state->RDRAM;
            const uint32_t D = 0x80136DC0u;
            const uint32_t idxArr = rd_be_u32(ram, D), tab = rd_be_u32(ram, D + 4);
            const uint32_t W = rd_be_u16(ram, D + 0x38), H = rd_be_u16(ram, D + 0x3A);
            if ((W == 0) || (H == 0) || (W > 256) || (H > 256) || !f5_vaddr_ok(idxArr, W * H * 2) || !f5_host_vaddr_ok(tab, 0x1E)) {
                return false;
            }
            thread_local std::vector<uint16_t> tiles;
            tiles.resize(size_t(W) * H);
            for (uint32_t c = 0; c < W * H; ++c) {
                tiles[c] = (uint16_t)(rd_be_u16(ram, idxArr + c * 2) & 0x1FFFu);
            }
            const uint32_t maxTile = *std::max_element(tiles.begin(), tiles.end());
            const uint32_t tableBytes = (maxTile + 1u) * 0x1Eu;
            if (!f5_host_vaddr_ok(tab, tableBytes)) {
                return false;
            }
            const int32_t waterLevel = (int32_t)rd_be_u32(ram, 0x801375C0u);
            // The renderer choice counts: the whole-map pass needs colours a map built for legacy terrain does not have.
            const uint64_t h = rs64lights::terrainMapKey(tiles.data(), tiles.size(), ram + (tab & 0x00FFFFFFu), tableBytes, tab, W, H) ^ (uint64_t(uint32_t(waterLevel)) * 0x9E3779B97F4A7C15ull) ^ (f5_static_terrain_enabled() ? 0x517CC1B727220A95ull : 0ull);
            if (!s_terrain_map || (h != s_terrain_hash)) {
                auto m = std::make_shared<rs64lights::TerrainMap>();
                m->width = W;
                m->height = H;
                m->heights.assign(size_t(W) * H * 25, 0);
                m->present.assign(size_t(W) * H, 0);
                m->texIds.assign(size_t(W) * H, 0);
                m->waterKind.assign(size_t(W) * H, 0);
                m->level = rd_be_u32(ram, 0x80130B70u);
                m->waterLevel = waterLevel;
                for (uint32_t c = 0; c < W * H; ++c) {
                    const uint32_t a = tab + uint32_t(tiles[c]) * 0x1Eu + 5u;
                    if (!f5_host_vaddr_ok(a, 25)) {
                        continue;
                    }
                    m->texIds[c] = (uint16_t)rd_be_u16(ram, a - 5u);
                    const uint8_t flags = ram[((a - 3u) & 0x00FFFFFFu) ^ 3];
                    m->waterKind[c] = (flags & 0x08) ? 1 : ((flags & 0x10) ? 2 : 0);
                    for (uint32_t k = 0; k < 25; ++k) {
                        m->heights[size_t(c) * 25 + k] = (int8_t)ram[((a + k) & 0x00FFFFFFu) ^ 3];
                    }
                    m->present[c] = 1;
                }
                rs64lights::buildTileCells(tiles.data(), tiles.size(), m->tileCell);

                // A runtime edit (or the tile table moving) keeps the level: only the changed cells and their border get new colours, and the
                // renderers update from baseVersion. Nothing changed (the table only moved): the map stays as it is.
                const std::shared_ptr<const rs64lights::TerrainMap> prev = s_terrain_map;
                const bool same = prev && (prev->width == W) && (prev->height == H) && (prev->level == m->level) && (prev->waterLevel == m->waterLevel)
                    && (prev->heightScale == m->heightScale) && (prev->colors.empty() != f5_static_terrain_enabled());
                uint32_t x0 = UINT32_MAX, z0 = UINT32_MAX, x1 = 0, z1 = 0;
                if (same) {
                    for (uint32_t c = 0; c < W * H; ++c) {
                        const bool changed = (memcmp(&m->heights[size_t(c) * 25], &prev->heights[size_t(c) * 25], 25) != 0) || (m->texIds[c] != prev->texIds[c])
                            || (m->waterKind[c] != prev->waterKind[c]) || (m->present[c] != prev->present[c]);
                        if (changed) {
                            x0 = std::min(x0, c % W);
                            z0 = std::min(z0, c / W);
                            x1 = std::max(x1, c % W);
                            z1 = std::max(z1, c / W);
                        }
                    }

                    if (x0 == UINT32_MAX) {
                        s_terrain_hash = h;
                        s_terrain_tab = tab;
                        s_refresh_ok = true;
                        return true;
                    }

                    x0 = (x0 > 0) ? (x0 - 1) : 0;
                    z0 = (z0 > 0) ? (z0 - 1) : 0;
                    x1 = std::min(x1 + 1, W - 1);
                    z1 = std::min(z1 + 1, H - 1);
                    m->baseVersion = prev->version;
                    m->dirtyX0 = x0;
                    m->dirtyZ0 = z0;
                    m->dirtyX1 = x1;
                    m->dirtyZ1 = z1;
                }

                if (f5_static_terrain_enabled()) {
                    if (same) {
                        m->colors = prev->colors;
                        f5_terrain_colors(ram, *m, x0, z0, x1, z1);
                    }
                    else {
                        f5_terrain_colors(ram, *m);
                    }
                }

                m->version = ++s_terrain_version;
                s_terrain_map = m;
                s_terrain_hash = h;
                s_terrain_tab = tab;
                if (rs64lights::config().log || f5_static_terrain_enabled()) {
                    std::fprintf(stderr, "[rt-terrain] map %ux%u tab=%08X version=%llu\n", W, H, tab, (unsigned long long)m->version);
                }
            }
            s_refresh_ok = true;
            return true;
        }
        // drawn: this task draws terrain.
        static void f5_capture_terrain(State* state, bool drawn) {
            static rs64lights::TerrainSource s_source;
            static bool s_ok = false;
            const uint8_t* ram = state->RDRAM;
            constexpr uint32_t kMapHeader = 0x80136DC0u;
            constexpr uint32_t kCurrentLevel = 0x80130B70u;
            const rs64lights::TerrainSource source{ rd_be_u32(ram, kMapHeader), rd_be_u32(ram, kMapHeader + 4), rd_be_u32(ram, kMapHeader + 0x38), rd_be_u32(ram, kCurrentLevel) };

            if (rs64lights::terrainMapRead(drawn, s_ok, source, s_source)) {
                s_ok = f5_refresh_terrain_map(state);
                s_source = source;
            }

            if (s_ok) {
                state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64Terrain.map = s_terrain_map;
            }
        }
        // Every terrain record notes its transform; heightfield records also note their record-space corner and HMP tile.
        static void f5_note_terrain_tile(State* state, const DisplayList* rec, bool flat) {
            auto& t = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64Terrain;
            const uint32_t ti = state->rsp->curTransformIndex;
            bool same = true;
            if ((t.transformIndex != UINT32_MAX) && (t.transformIndex != ti)) {
                const auto& wt = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].drawData.worldTransforms;
                same = (ti < wt.size()) && (t.transformIndex < wt.size()) && (memcmp(&wt[ti], &wt[t.transformIndex], sizeof(wt[ti])) == 0);
            }
            rs64lights::noteTerrainTransform(t, ti, same);
            if (flat || (s_terrain_tab == 0)) {
                return;
            }
            const int64_t rel = (int64_t)((rec[1].w0 & 0x00FFFFFFu) | 0x80000000u) - 5 - (int64_t)s_terrain_tab;
            if ((rel < 0) || ((rel % 0x1E) != 0)) {
                return;
            }
            rs64lights::TerrainSample s;
            s.x = (int16_t)(rec[4].w0 >> 16) + s_mv_off_x;
            s.z = (int16_t)(rec[4].w1 >> 16) + s_mv_off_z;
            s.tile = (uint32_t)(rel / 0x1E);
            t.samples.push_back(s);
        }
        static uint64_t s_sun_task = ~0ull;
        // 1 = never casts (laser bolt), 2 = its cutout faces never cast (light-source glow card).
        static uint8_t s_pending_nocast = 0;
        static bool s_pending_craft = false;
        // Mesh-registry key of the part armed for the next vertex load (that part's transform), for light presets attached to a mesh; empty = none.
        static std::string s_pending_mesh;
        // The task that armed it: an armed part with no vertex load in that task must not fire in the next one, under its first transform.
        static uint64_t s_pending_mesh_task = ~0ull;
        // How the pending name was found, for pause_when_drawn's report: a scene node, or a call into a registered chunk (its address).
        static std::string s_pending_mesh_src;
        static void f5_push_light(State* state, const rs64lights::Candidate& c) {
            auto& lights = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64Lights;
            if (lights.size() < 512) {
                lights.push_back(c);
                lights.back().viewIndex = state->rsp->curViewProjIndex;
            }
            static uint64_t s_task = ~0ull;
            static uint32_t s_tasks = 0, s_sprites = 0, s_lasers = 0;
            if (rs64lights::config().log) {
                if (state->displayListCounter != s_task) {
                    s_task = state->displayListCounter;
                    if ((++s_tasks % 300) == 0) {
                        std::fprintf(stderr, "[rt-lights] 300 tasks: sprite candidates=%u laser candidates=%u\n", s_sprites, s_lasers);
                        s_sprites = 0;
                        s_lasers = 0;
                    }
                }
                ++((c.kind == rs64lights::KindLaser) ? s_lasers : s_sprites);
            }
        }
        // Effect-sprite light-preset key: "spr:<texture name>" (e.g. "spr:explo008", the sprite-animation frame's name) of the texture record
        // whose texels the last loadBlock read: the game's record table (count u16 0x80128EF0, table 0x80128F08, 0x24 each: texel size u16 +0x0C,
        // texel address +0x10, name +0x14). Empty when no record holds the block.
        static std::string f5_sprite_key_lookup(State* state, uint32_t block);
        // Cached per task: a frame's sprites reuse a few textures.
        static std::string f5_sprite_key(State* state) {
            const uint32_t block = 0x80000000u | (state->rdp->rs64BlockAddress & 0x00FFFFFFu);
            if ((state->rdp->rs64BlockBytes == 0) || !f5_host_vaddr_ok(block, 4)) {
                return std::string();
            }
            static std::unordered_map<uint32_t, std::string> s_keys;
            static uint64_t s_task = ~0ull;
            if (s_task != state->displayListCounter) {
                s_task = state->displayListCounter;
                s_keys.clear();
            }
            const auto it = s_keys.find(block);
            if (it != s_keys.end()) {
                return it->second;
            }
            return s_keys[block] = f5_sprite_key_lookup(state, block);
        }
        static std::string f5_sprite_key_lookup(State* state, uint32_t block) {
            const uint8_t* ram = state->RDRAM;
            const uint32_t count = rd_be_u16(ram, 0x80128EF0u), table = rd_be_u32(ram, 0x80128F08u);
            for (uint32_t i = 0; (i < count) && (i < 8192); ++i) {
                const uint32_t e = table + i * 0x24u;
                if (!f5_host_vaddr_ok(e, 0x24)) {
                    break;
                }
                const uint32_t texels = rd_be_u32(ram, e + 0x10);
                if ((block < texels) || (block - texels >= rd_be_u16(ram, e + 0x0C))) {
                    continue;
                }
                char name[17];
                for (int c = 0; c < 16; ++c) {
                    name[c] = (char)ram[((e + 0x14 + c) & 0x00FFFFFFu) ^ 3];
                }
                name[16] = '\0';
                return name[0] ? "spr:" + std::string(name) : std::string();
            }
            return std::string();
        }
        // The bound sprite frame's brightness (rs64lights::spriteEmission) scales the lights pushed since firstLight: colour from the render tile, coverage from
        // the next tile when the combiner samples it (the mask). TMEM holds this frame only once fullSync runs the loads, so the weight is applied there.
        static void f5_sprite_emission(State* state, size_t firstLight) {
            const auto toTile = [](const LoadTile& t) {
                return rs64lights::TmemTile{ t.fmt, t.siz, t.tmem, t.line, t.palette, uint32_t(((t.lrs - t.uls) >> 2) + 1), uint32_t(((t.lrt - t.ult) >> 2) + 1), t.shifts, t.shiftt };
            };
            Workload& wl = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor];
            if (wl.rs64Lights.size() <= firstLight) {
                return;
            }
            const uint32_t tile = state->rsp->textureState.tile & 7u;
            const auto& cc = state->rdp->colorCombinerStack[state->rdp->colorCombinerStackSize - 1];
            Workload::RS64SpriteEmission e;
            e.loadCount = uint32_t(wl.drawData.loadOperations.size());
            e.first = uint32_t(firstLight);
            e.last = uint32_t(wl.rs64Lights.size());
            e.color = toTile(state->rdp->tiles[tile]);
            e.mask = toTile(state->rdp->tiles[(tile + 1) & 7u]);
            e.masked = cc.usesTexture(state->rdp->otherMode, 1, false);
            wl.rs64SpriteEmissions.push_back(e);
        }
        // Light presets keyed by this sprite: their lights at the sprite (at: its placement), radius x its camera size (capped as the automatic light's), brightness x its PRIM
        // alpha x at.intensity (the frame's brightness weight) so they fade with it. Records the key for the Lights tab's picker. True when a preset matched (its lights, or none, replace
        // the automatic sprite light).
        static bool f5_push_sprite_presets(State* state, const std::string& key, uint32_t prim, float cameraSize, const rs64lights::Candidate& at) {
            if (key.empty()) {
                return false;
            }
            PresetLightsLibraryInspector& inspector = state->lightsLibraryInspector;
            if (inspector.seenSprites.size() < 4096) {
                inspector.seenSprites[key] = prim;
            }
            if (rs64lights::config().log) {
                static std::set<std::string> s_logged;
                if ((s_logged.size() < 512) && s_logged.insert(key).second) {
                    std::fprintf(stderr, "[rt-lights] sprite %s prim=%08X\n", key.c_str(), prim);
                }
            }
            bool matched = false;
            for (const auto& it : state->lightsLibrary.presetMap) {
                const PresetLights& preset = it.second;
                if (!preset.enabled || !preset.appliesTo(inspector.currentLevel) || !PresetLights::meshMatches(preset.sprite, key)) {
                    continue;
                }
                matched = true;
                for (const auto& lightIt : preset.lightMap) {
                    if (!lightIt.second.enabled) {
                        continue;
                    }
                    const interop::PointLight& d = lightIt.second.description;
                    rs64lights::Candidate c = at;
                    c.color[0] = d.diffuseColor.x;
                    c.color[1] = d.diffuseColor.y;
                    c.color[2] = d.diffuseColor.z;
                    c.radius = std::min(cameraSize * d.attenuationRadius, rs64lights::config().spriteRadiusMax);
                    c.intensity = at.intensity * float(prim & 0xFFu) / 255.0f;
                    c.falloff = d.attenuationExponent;
                    c.shadowStart = cameraSize;
                    c.kind = rs64lights::KindSprite;
                    c.priority = (preset.priority >= 0) ? preset.priority : rs64lights::PrioritySprite;
                    c.flicker = d.flickerIntensity;
                    const std::string id = it.first + '/' + lightIt.first;
                    c.seed = uint32_t(rs64lights::fnv1a64(reinterpret_cast<const uint8_t*>(id.data()), id.size()));
                    f5_push_light(state, c);
                }
            }
            return matched;
        }
        // The game's blinking lamps (func_80071928's draw list) use texture record "halo" (material slot 20 -> record 19): each one drawn is a
        // lamp mark (its screen spot, size, PRIM colour and fade) that lamp presets' lights at the glw hardpoints match against (fillRS64Lights).
        void f5_lamp_light(State* state, float cx, float cy, float halfW) {
            if (!rs64lights::config().enabled || !(halfW > 0.0f) || (f5_sprite_key(state) != "spr:halo")) {
                return;
            }
            const auto& prim = state->rdp->primColorStack[state->rdp->primColorStackSize - 1];
            rs64lights::Candidate mark;
            mark.kind = rs64lights::KindLampMark;
            mark.local[0] = cx;
            mark.local[1] = cy;
            mark.screenHalf = halfW;
            mark.color[0] = float(prim.x);
            mark.color[1] = float(prim.y);
            mark.color[2] = float(prim.z);
            mark.intensity = float(prim.w);
            // The workload being parsed gets its id when it is advanced (State::advanceWorkload): the next one.
            rs64lights::addLampMark(state->workloadId + 1, mark);
        }
        // pause_when_drawn: reports the key when one of the vertices just loaded into slots [first, first + n) is inside the view.
        static void f5_report_drawn(State* state, const std::string& key, uint32_t first, uint32_t n) {
            if (key.empty() || !rs64mcp::drawWatchArmed()) {
                return;
            }
            const auto& pt = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].drawData.posTransformed;
            for (uint32_t k = 0; k < n; ++k) {
                const uint32_t gi = state->rsp->indices[first + k];
                if (gi >= pt.size()) {
                    continue;
                }
                const float x = (float)pt[gi][0], y = (float)pt[gi][1], w = (float)pt[gi][3];
                if ((w > 0.0f) && (std::fabs(x) <= w) && (std::fabs(y) <= w)) {
                    rs64mcp::drawWatchSeen(key);
                    return;
                }
            }
        }
        // F1 Lights-tab presets attached to this part's mesh key: their lights in the part's model space, once per part per transform. Lists the key for the tab's Mesh picker.
        // A mesh key's matching presets and their enabled lights (with each light's flicker seed), worked out once per task: every instance of a model repeats its keys.
        struct F5MeshPresetMatch {
            const std::string* name;
            const PresetLights* preset;
            std::vector<std::pair<const PresetLights::Light*, uint32_t>> lights;
        };
        static const std::vector<F5MeshPresetMatch>& f5_mesh_preset_matches(State* state, const std::string& key) {
            static std::unordered_map<std::string, std::vector<F5MeshPresetMatch>> s_matches;
            static uint64_t s_task = ~0ull;
            if (s_task != state->displayListCounter) {
                s_task = state->displayListCounter;
                s_matches.clear();
            }
            auto found = s_matches.find(key);
            if (found != s_matches.end()) {
                return found->second;
            }
            PresetLightsLibraryInspector& inspector = state->lightsLibraryInspector;
            if (inspector.seenMeshes.size() < 4096) {
                inspector.seenMeshes.insert(key);
            }
            std::vector<F5MeshPresetMatch> matches;
            for (const auto& it : state->lightsLibrary.presetMap) {
                const PresetLights& preset = it.second;
                if (!preset.enabled || !preset.appliesTo(inspector.currentLevel) || !PresetLights::meshMatches(preset.mesh, key)) {
                    continue;
                }
                F5MeshPresetMatch m{ &it.first, &preset, {} };
                for (const auto& lightIt : preset.lightMap) {
                    if (lightIt.second.enabled) {
                        // Each light flickers on its own sequence, the same on every copy of the part.
                        const std::string id = it.first + '/' + lightIt.first;
                        m.lights.emplace_back(&lightIt.second, uint32_t(rs64lights::fnv1a64(reinterpret_cast<const uint8_t*>(id.data()), id.size())));
                    }
                }
                matches.push_back(std::move(m));
            }
            return s_matches.emplace(key, std::move(matches)).first->second;
        }
        // Mesh-keyed light presets for the part being drawn. Where emissive flags, casters and the traced scene are built: RS64
        // docs/engine/rendering-and-ray-tracing.md#putting-ray-tracing-on-geometry.
        static void f5_push_mesh_presets(State* state, const std::string& key)
        {

            PresetLightsLibraryInspector& inspector = state->lightsLibraryInspector;
            const uint32_t ti = state->rsp->curTransformIndex;
            static std::string s_lastKey;
            static uint32_t s_lastTransform = UINT32_MAX;
            static uint64_t s_lastTask = ~0ull;

            if ((key == s_lastKey) && (ti == s_lastTransform) && (s_lastTask == state->displayListCounter))
            {
                return;
            }

            s_lastKey = key;
            s_lastTransform = ti;
            s_lastTask = state->displayListCounter;
            state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64MeshKeys[ti] = key;

            const bool projectile = rs64lights::laserBolt(key.c_str());

            for (const F5MeshPresetMatch& match : f5_mesh_preset_matches(state, key))
            {
                const PresetLights& preset = *match.preset;
                Workload& wl = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor];

                if ((*match.name == inspector.selectedPresetName) && (wl.rs64MeshPickTransform == UINT32_MAX))
                {
                    wl.rs64MeshPickTransform = ti;
                    wl.rs64MeshPickView = state->rsp->curViewProjIndex;
                }

                for (const auto& [light, seed] : match.lights)
                {
                    const interop::PointLight& d = light->description;
                    rs64lights::Candidate c;
                    c.transformIndex = ti;
                    c.local[0] = d.position.x;
                    c.local[1] = d.position.y;
                    c.local[2] = d.position.z;
                    c.color[0] = d.diffuseColor.x;
                    c.color[1] = d.diffuseColor.y;
                    c.color[2] = d.diffuseColor.z;
                    c.radius = d.attenuationRadius;
                    c.intensity = 1.0f;
                    c.falloff = d.attenuationExponent;
                    c.shadowStart = d.shadowOffset;
                    c.kind = rs64lights::KindMesh;
                    c.modelUnits = !preset.cameraUnits;
                    c.lampGated = preset.lamp;
                    c.projectile = projectile;
                    c.priority = (preset.priority >= 0) ? preset.priority : (c.projectile ? rs64lights::PriorityLaser : rs64lights::PriorityMesh);
                    c.dir[0] = d.direction.x;
                    c.dir[1] = d.direction.y;
                    c.dir[2] = d.direction.z;
                    c.spotMaxCos = d.spotMaxCosine;
                    c.spotFalloffCos = d.spotFalloffCosine;
                    c.flicker = d.flickerIntensity;
                    c.seed = seed;

                    f5_push_light(state, c);
                }
            }
        }

        // ROGUESQ_DUMP_MESH_VERTS=<mesh name prefix>: unique (part, model-space position, colour) of that mesh's vertices, written once to dumps/mesh-verts-<prefix>.txt after 300 tasks.
        static void f5_mesh_vertex_dump(State* state, const RSP::Vertex* v, uint32_t n) {
            static const std::string s_prefix = []() { const char* e = std::getenv("ROGUESQ_DUMP_MESH_VERTS"); return std::string((e != nullptr) ? e : ""); }();
            static bool s_done = false;
            if (s_prefix.empty() || s_done) {
                return;
            }
            static std::set<std::string> s_rows;
            static uint64_t s_task = ~0ull;
            static uint32_t s_tasks = 0;
            if (state->displayListCounter != s_task) {
                s_task = state->displayListCounter;
                if (!s_rows.empty() && ((++s_tasks % 300) == 0)) {
                    const std::string path = "dumps/mesh-verts-" + s_prefix + ".txt";
                    if (FILE* f = std::fopen(path.c_str(), "w")) {
                        for (const std::string& r : s_rows) {
                            std::fprintf(f, "%s\n", r.c_str());
                        }
                        std::fclose(f);
                        std::fprintf(stderr, "[mesh-verts] wrote %zu vertices to %s\n", s_rows.size(), path.c_str());
                    }
                    s_done = true;
                    return;
                }
            }
            F5MeshRegistry& reg = f5_mesh_registry(state);
            const uint32_t d = f5_depth(state);
            const uint32_t base = (d < (uint32_t)F5_MAX_DEPTH) ? (s_chunk_base[d] & 0x00FFFFFFu) : 0u;
            const auto it = reg.chunkMesh.find(base);
            if ((it == reg.chunkMesh.end()) || (reg.names[it->second].compare(0, s_prefix.size(), s_prefix) != 0) || (s_rows.size() >= 20000)) {
                return;
            }
            for (uint32_t i = 0; i < n; ++i) {
                char row[128];
                std::snprintf(row, sizeof row, "%s %d %d %d %02X%02X%02X%02X", reg.names[it->second].c_str(), v[i].x, v[i].y, v[i].z, v[i].color.r, v[i].color.g, v[i].color.b, v[i].color.a);
                s_rows.insert(row);
            }
        }

        template <int OP>
        static void f5_mesh_probe(State* state, const DisplayList* dl) {
            static const bool s_on = rs64env::on("ROGUESQ_LOG_MESH_ID", false);
            if (!s_on) return;
            F5MeshProbe& p = s_mesh_probe;
            F5MeshRegistry& reg = f5_mesh_registry(state);
            const uint8_t* ram = state->RDRAM;
            if (state->displayListCounter != p.task) {
                p.task = state->displayListCounter;
                p.frameMeshSum += p.frameMeshes.size();
                p.frameMeshMax = std::max<uint64_t>(p.frameMeshMax, p.frameMeshes.size());
                p.frameMeshes.clear();
                if (++p.tasks % 300 == 0) {
                    const uint64_t faces = p.mesh + p.terrain + p.sprite + p.other;
                    std::fprintf(stderr, "[mesh-id] 300 tasks: faces=%llu mesh-DL=%llu (%.1f%%, under node %.1f%%) terrain=%llu sprite=%llu other-inline=%llu (under node %.1f%%) | calls=%llu into mesh DL=%llu | vtx loads mesh=%llu inline=%llu | meshes/frame avg=%.1f max=%llu, distinct this run=%zu\n",
                        (unsigned long long)faces, (unsigned long long)p.mesh, faces ? 100.0 * p.mesh / faces : 0.0, p.mesh ? 100.0 * p.meshNode / p.mesh : 0.0,
                        (unsigned long long)p.terrain, (unsigned long long)p.sprite, (unsigned long long)p.other, p.other ? 100.0 * p.otherNode / p.other : 0.0,
                        (unsigned long long)p.calls, (unsigned long long)p.callsMesh, (unsigned long long)p.vtxMesh, (unsigned long long)p.vtxInline,
                        p.frameMeshSum / 300.0, (unsigned long long)p.frameMeshMax, p.runMeshes.size());
                    {
                        std::vector<std::pair<uint64_t, uint32_t>> v;
                        for (const auto& kv : p.inlineByMesh) v.emplace_back(kv.second, kv.first);
                        std::sort(v.rbegin(), v.rend());
                        std::fprintf(stderr, "[mesh-id] inline faces by node mesh:");
                        for (size_t k = 0; k < v.size() && k < 10; ++k) std::fprintf(stderr, " %s=%llu", (v[k].second == 0xFFFFFFFFu) ? "no-node" : (v[k].second == 0xFFFFFFFEu) ? "node-unresolved" : (v[k].second < reg.names.size()) ? reg.names[v[k].second].c_str() : "stale", (unsigned long long)v[k].first);
                        std::fprintf(stderr, "\n");
                        p.inlineByMesh.clear();
                        std::vector<std::pair<uint64_t, uint64_t>> u;
                        for (const auto& kv : p.unresolved) u.emplace_back(kv.second, kv.first);
                        std::sort(u.rbegin(), u.rend());
                        std::fprintf(stderr, "[mesh-id] unresolved node:drawable:");
                        for (size_t k = 0; k < u.size() && k < 8; ++k) std::fprintf(stderr, " %08X:%08X=%llu", (uint32_t)(u[k].second >> 32), (uint32_t)u[k].second, (unsigned long long)u[k].first);
                        std::fprintf(stderr, "\n");
                        p.unresolved.clear();
                    }
                    std::fprintf(stderr, "[mesh-id] terrain: distinct height ptrs=%zu range %08X-%08X, tile positions seen=%zu, same pos -> same heights %llu / different %llu\n",
                        p.tileH.size(), p.hMin, p.hMax, p.tileAt.size(), (unsigned long long)p.tileSame, (unsigned long long)p.tileDiff);
                    std::fflush(stderr);
                    {
                        static const char* const kSrc[4] = { "mesh-DL", "inline", "terrain", "sprite" };
                        std::fprintf(stderr, "[mesh-id] render class (opaque/cutout/xlu/no-zupd):");
                        for (int s = 0; s < 4; ++s) std::fprintf(stderr, " %s=%llu/%llu/%llu/%llu", kSrc[s], (unsigned long long)p.cls[s][0], (unsigned long long)p.cls[s][1], (unsigned long long)p.cls[s][2], (unsigned long long)p.cls[s][3]);
                        std::fprintf(stderr, "\n");
                        std::vector<std::pair<uint64_t, uint32_t>> v;
                        for (const auto& kv : p.cutoutByMesh) v.emplace_back(kv.second, kv.first);
                        std::sort(v.rbegin(), v.rend());
                        std::fprintf(stderr, "[mesh-id] cutout faces by mesh:");
                        for (size_t k = 0; k < v.size() && k < 12; ++k) std::fprintf(stderr, " %s=%llu", (v[k].second >= 0xFFFFFFF0u) ? kSrc[v[k].second - 0xFFFFFFF0u] : (v[k].second < reg.names.size()) ? reg.names[v[k].second].c_str() : "stale", (unsigned long long)v[k].first);
                        std::fprintf(stderr, "\n[mesh-id] cutout othermode-L:");
                        std::vector<std::pair<uint64_t, uint32_t>> mds;
                        for (const auto& kv : p.cutoutModes) mds.emplace_back(kv.second, kv.first);
                        std::sort(mds.rbegin(), mds.rend());
                        for (size_t k = 0; k < mds.size() && k < 6; ++k) std::fprintf(stderr, " %04X=%llu", mds[k].second, (unsigned long long)mds[k].first);
                        std::fprintf(stderr, "\n");
                        std::memset(p.cls, 0, sizeof(p.cls));
                        p.cutoutByMesh.clear();
                        p.cutoutModes.clear();
                    }
                    p.tileH.clear();
                    p.tileSame = p.tileDiff = 0;
                    p.hMin = ~0u;
                    p.hMax = 0;
                    p.mesh = p.meshNode = p.terrain = p.sprite = p.other = p.otherNode = p.vtxMesh = p.vtxInline = p.calls = p.callsMesh = p.frameMeshSum = p.frameMeshMax = 0;
                }
            }
            const uint32_t d = f5_depth(state);
            const uint32_t base = (d < (uint32_t)F5_MAX_DEPTH) ? (s_chunk_base[d] & 0x00FFFFFFu) : 0u;
            const auto it = reg.chunkMesh.find(base);
            const bool inMesh = (it != reg.chunkMesh.end());
            const bool underNode = f5_lookup_node_id(p.lastMv) != 0;
            switch (OP) {
                case 0x01:
                    if (((dl->w0 >> 16) & 1u) == 0) p.lastMv = dl->w1;
                    break;
                case 0x06:
                    ++p.calls;
                    if (reg.chunkMesh.count(state->rsp->fromSegmentedMasked(dl->w1) & 0x00FFFFFFu)) ++p.callsMesh;
                    break;
                case 0x04:
                    ++(inMesh ? p.vtxMesh : p.vtxInline);
                    break;
                case 0x05:
                    if (((dl->w0 >> 16) & 0xFFu) == 0x05u) {
                        ++p.terrain;
                        const uint32_t hptr = dl[1].w0;
                        const int32_t tx = (int16_t)(dl[4].w0 >> 16) + s_mv_off_x, tz = (int16_t)(dl[4].w1 >> 16) + s_mv_off_z;
                        const uint64_t key = ((uint64_t)(uint32_t)tx << 32) ^ (uint32_t)tz ^ ((uint64_t)(dl[4].w1 & 0xFFFFu) << 48);
                        p.tileH.insert(hptr);
                        auto ins = p.tileAt.emplace(key, hptr);
                        if (!ins.second) {
                            ++(ins.first->second == hptr ? p.tileSame : p.tileDiff);
                            ins.first->second = hptr;
                        }
                        p.hMin = std::min(p.hMin, hptr);
                        p.hMax = std::max(p.hMax, hptr);
                    }
                    break;
                case 0xBD:
                case 0x0A:
                    ++p.sprite;
                    break;
                case 0xBF:
                case 0x08:
                case 0xB4:
                case 0x13:
                    if (inMesh) {
                        ++p.mesh;
                        p.meshNode += underNode ? 1 : 0;
                        p.frameMeshes.insert(it->second);
                        if (p.runMeshes.insert(it->second).second && p.runMeshes.size() <= 400) std::fprintf(stderr, "[mesh-id] first draw: %s\n", reg.names[it->second].c_str());
                    } else {
                        ++p.other;
                        const uint32_t node = f5_lookup_node_id(p.lastMv);
                        const uint32_t item = (node >= 0x80000000u) ? rd_be_u32(ram, node + 0x10) : 0u;
                        const uint32_t md = f5_vaddr_ok(item, 0x10) ? rd_be_u32(ram, item + 8) : 0u;
                        const auto mi = reg.md1Mesh.find(md);
                        ++p.inlineByMesh[(mi != reg.md1Mesh.end()) ? mi->second : (node ? 0xFFFFFFFEu : 0xFFFFFFFFu)];
                        if ((mi == reg.md1Mesh.end()) && node) {
                            ++p.unresolved[((uint64_t)node << 32) | md];
                        }
                        p.otherNode += underNode ? 1 : 0;
                    }
                    break;
                default:
                    break;
            }
            const bool tile05 = (OP == 0x05) && (((dl->w0 >> 16) & 0xFFu) == 0x05u);
            const bool sprite = (OP == 0xBD) || (OP == 0x0A);
            const bool tri = (OP == 0xBF) || (OP == 0x08) || (OP == 0xB4) || (OP == 0x13);
            if (tile05 || sprite || tri) {
                const uint32_t L = state->rdp->otherMode.L;
                const int src = tile05 ? 2 : sprite ? 3 : inMesh ? 0 : 1;
                int cls = 0;
                if ((L & ZMODE_MASK) == ZMODE_XLU) cls = 2;
                else if (((L & (3u << G_MDSFT_ALPHACOMPARE)) != 0) || ((L & (CVG_X_ALPHA | ALPHA_CVG_SEL)) == (CVG_X_ALPHA | ALPHA_CVG_SEL))) cls = 1;
                else if ((L & Z_UPD) == 0) cls = 3;
                ++p.cls[src][cls];
                if (cls == 1) {
                    const uint32_t node = f5_lookup_node_id(p.lastMv);
                    const uint32_t item = (node >= 0x80000000u) ? rd_be_u32(ram, node + 0x10) : 0u;
                    const uint32_t md = f5_vaddr_ok(item, 0x10) ? rd_be_u32(ram, item + 8) : 0u;
                    const auto mi = reg.md1Mesh.find(md);
                    const uint32_t key = inMesh ? it->second : (mi != reg.md1Mesh.end()) ? mi->second : 0xFFFFFFF0u + (uint32_t)src;
                    ++p.cutoutByMesh[key];
                    ++p.cutoutModes[L & 0xFFFFu];
                }
            }
        }
        template <int OP>
        static void f5_bounded(State* state, DisplayList** dl) {
            if (f5_ran_off_chunk(state, *dl)) {
                f5_next_chunk(state, dl);
                return;
            }
            // Per-task budgets: a stale call into recycled chunks otherwise storms the parser with thousands of
            // garbage faces. Ending the task drops the rest of one frame (HUD included), so the caps sit well above
            // a long draw distance with distant stand-ins (Rescue on Kessel at 8x passes 4096 faces).
            static const uint32_t s_entry_cap = uint32_t(rs64env::integer("ROGUESQ_F5_ENTRY_CAP", 16384));
            static const uint32_t s_face_cap = uint32_t(rs64env::integer("ROGUESQ_F5_FACE_CAP", 65536));
            if (s_task_entries > s_entry_cap || s_task_faces > s_face_cap) {
                s_task_budget_trip = 1;
                static int s_n = 0;
                if (gbi_log_enabled() && ++s_n <= 8) { std::fprintf(stderr, "[gbi-f5] task budget exceeded (entries %u faces %u); ending task\n", s_task_entries, s_task_faces); std::fflush(stderr); }
                // ROGUESQ_DUMP_ON_BUDGET=<path>: RDRAM snapshot at the first budget trip (walk it offline with
                // tools/validate/f5_dl_walk.py from the task's data_ptr to see where the list enters freed chunks).
                static const char* s_dump = std::getenv("ROGUESQ_DUMP_ON_BUDGET");
                static bool s_dumped = false;
                if (s_dump && *s_dump && !s_dumped) {
                    s_dumped = true;
                    const uint32_t n = s_hop_n < 4096 ? s_hop_n : 4096;
                    std::fprintf(stderr, "[gbi-f5] budget trip: last %u chunk transitions (from -> to depth: first payload words)\n", n);
                    for (uint32_t i = 0; i < n; ++i) { const F5Hop& h = s_hops[(s_hop_n - n + i) & 4095]; std::fprintf(stderr, "  %06X -> %06X d%u: %08X %08X\n", h.from, h.to, h.depth, h.w0, h.w1); }
                    if (FILE* f = std::fopen(s_dump, "wb")) {
                        std::vector<uint8_t> buf(0x800000);   // heap: a static here would be instantiated per opcode
                        for (uint32_t i = 0; i < buf.size(); ++i) buf[i] = state->RDRAM[i ^ 3];
                        std::fwrite(buf.data(), 1, buf.size(), f); std::fclose(f);
                        std::fprintf(stderr, "[gbi-f5] budget dump written: %s\n", s_dump); std::fflush(stderr);
                    }
                }
                while (!state->returnAddressStack.empty()) state->popReturnAddress();
                *dl = nullptr;
                return;
            }
            f5_mesh_probe<OP>(state, *dl);
            if (rs64lights::sceneCaptureEnabled(rs64lights::config()) && (state->displayListCounter != s_sun_task)) {
                s_sun_task = state->displayListCounter;
                f5_capture_sun(state);
                if (rs64lights::config().shadowTerrain) {
                    f5_capture_terrain(state, false);
                }
            }
            if (s_inner[OP]) {
                s_inner[OP](state, dl);
            } else {
                static int s_n = 0;
                if (gbi_log_enabled() && ++s_n <= 4) {
                    std::fprintf(stderr, "[gbi-f5] unknown op 0x%02X w0=0x%08X w1=0x%08X\n", OP, (*dl)->w0, (*dl)->w1);
                    std::fflush(stderr);
                }
            }
        }
        template <int... I>
        static void f5_install_bounded(GBI* gbi, std::integer_sequence<int, I...>) {
            ((s_inner[I] = gbi->map[I], gbi->map[I] = &f5_bounded<I>), ...);
        }

        // 0xB5 / 0x12: continue in the chunk named by the current chunk header (w1 ignored).
        void op_b5_next_chunk(State* state, DisplayList** dl) {
            f5_next_chunk(state, dl);
        }

        // Mesh i's no-cast mark: the registry's (laser bolts 1, glow cards 2), or 1 when an enabled emissive light preset names its key (3 when the preset is translucentOnly).
        static uint8_t f5_mesh_nocast(State* state, F5MeshRegistry& reg, uint32_t i) {
            if ((reg.noCast[i] != 0) || state->rs64EmissiveMeshes.empty()) {
                return reg.noCast[i];
            }
            if (reg.emissiveGen.size() < reg.names.size()) {
                reg.emissiveGen.resize(reg.names.size(), UINT32_MAX);
                reg.emissive.resize(reg.names.size(), 0);
            }
            if (reg.emissiveGen[i] != state->rs64EmissiveGeneration) {
                reg.emissiveGen[i] = state->rs64EmissiveGeneration;
                reg.emissive[i] = 0;
                for (size_t m = 0; m < state->rs64EmissiveMeshes.size(); m++) {
                    if (PresetLights::meshMatches(state->rs64EmissiveMeshes[m], reg.names[i])) {
                        const uint8_t kind = (m < state->rs64EmissiveTranslucent.size()) ? state->rs64EmissiveTranslucent[m] : 0;
                        reg.emissive[i] = (kind == 2) ? 4 : ((kind == 1) ? 3 : 1);
                        if (rs64lights::config().log) {
                            std::fprintf(stderr, "[rt-lights] emissive mesh %s\n", reg.names[i].c_str());
                        }
                        break;
                    }
                }
            }
            return reg.emissive[i];
        }

        // A call or branch into a registered mesh chunk arms its no-cast mark, and its mesh key for light presets unless the part's own modelview load
        // (op_01) named one: a chunk address can belong to another model in the hangar, which put engine lights on the wrong transform.
        static void f5_arm_mesh_emitters(State* state, uint32_t target) {
            if (!rs64lights::emitterLookupEnabled(rs64lights::config()) && !rs64mcp::drawWatchArmed()) {
                return;
            }
            F5MeshRegistry& reg = f5_mesh_registry(state);
            const auto it = reg.chunkMesh.find(target & 0x00FFFFFFu);
            // A stale mesh's registered chunks belong to whatever reused that memory (a collected pickup's light stuck to the player's craft).
            if ((it == reg.chunkMesh.end()) || reg.stale[it->second]) {
                return;
            }
            // The marks follow the mesh the part's modelview load named, as its key does: a chunk shared with another mesh dropped the engine glow every other frame.
            if (!s_pending_mesh.empty() && (s_pending_mesh_task == state->displayListCounter) && (s_pending_mesh_src == "node")) {
                return;
            }
            s_pending_nocast = f5_mesh_nocast(state, reg, it->second);
            s_pending_craft = (reg.craft[it->second] != 0);
            if (s_pending_mesh.empty()) {
                s_pending_mesh = reg.names[it->second];
                s_pending_mesh_task = state->displayListCounter;
                s_pending_mesh_src = "chunk " + std::to_string(target & 0x00FFFFFFu);
            }
        }

        // 0x07: branch to chunk w1.
        void op_07_branch(State* state, DisplayList** dl) {
            const uint32_t target = state->rsp->fromSegmentedMasked((*dl)->w1);
            if (target == 0 || target + 0x108u > F5_CHUNK_RAM_END) { GBI_F3D::endDl(state, dl); return; }
            f5_arm_mesh_emitters(state, target);
            f5_enter_chunk(state, dl, target);
        }

        // 0x06: call chunk w1 (push). Only the plain form is a call; Factor 5 reuses byte 0x06 with
        // data in the low 24 bits otherwise.
        void op_06_strict_dl(State* state, DisplayList** dl) {
            const uint32_t w0Payload = (*dl)->w0 & 0x00FEFFFF;
            if (w0Payload != 0) {
                static int s_skip = 0;
                if (gbi_log_enabled() && ++s_skip <= 8) {
                    std::fprintf(stderr, "[gbi-f5] G_DL skip w0=0x%08X w1=0x%08X\n", (*dl)->w0, (*dl)->w1);
                    std::fflush(stderr);
                }
                return;
            }
            const uint32_t target = state->rsp->fromSegmentedMasked((*dl)->w1);
            if (target == 0 || target + 0x108u > F5_CHUNK_RAM_END) return;
            f5_arm_mesh_emitters(state, target);
            if (((*dl)->w0 >> 16) & 1) {
                f5_enter_chunk(state, dl, target);
            } else {
                state->pushReturnAddress(*dl);
                f5_enter_chunk(state, dl, target);
            }
        }

        // ROGUESQ_LOG_TERRAIN_CRACKS=1: per task, compare every tile-edge point's world height with the
        // neighbour tile's value at the same position; logs mismatches (cracks) every 5 s.
        static void f5_terrain_crack_check(State* state, int32_t x0, int32_t z0, float step, const float y5[25], int kind) {
            static const bool s_on = rs64env::on("ROGUESQ_LOG_TERRAIN_CRACKS", false);
            if (!s_on) return;
            static std::unordered_map<uint64_t, std::pair<float, int>> s_pts;
            static uint64_t s_task = ~0ull;
            static unsigned s_cmp = 0, s_bad = 0, s_pairBad[3][3] = {}, s_pairCmp[3][3] = {}; static float s_max = 0.0f, s_pairMax[3][3] = {};
            static auto s_last = std::chrono::steady_clock::now();
            if (state->displayListCounter != s_task) { s_task = state->displayListCounter; s_pts.clear(); }
            const int k = std::clamp(kind, 0, 2);
            for (int r = 0; r < 5; ++r) for (int c = 0; c < 5; ++c) {
                if (r != 0 && r != 4 && c != 0 && c != 4) continue;
                const int32_t px = x0 + (int32_t)std::lround(c * step), pz = z0 + (int32_t)std::lround(r * step);
                const uint64_t key = ((uint64_t)(uint32_t)px << 32) | (uint32_t)pz;
                const float yv = y5[r * 5 + c];
                auto it = s_pts.find(key);
                if (it == s_pts.end()) { s_pts.emplace(key, std::make_pair(yv, k)); continue; }
                ++s_cmp;
                s_pairCmp[std::min(k, it->second.second)][std::max(k, it->second.second)]++;
                const float dlt = std::fabs(it->second.first - yv);
                if (dlt > 1.0f) {
                    ++s_bad;
                    s_max = std::max(s_max, dlt);
                    const int a = std::min(k, it->second.second), b = std::max(k, it->second.second);
                    s_pairBad[a][b]++;
                    s_pairMax[a][b] = std::max(s_pairMax[a][b], dlt);
                }
            }
            const auto now = std::chrono::steady_clock::now();
            if (now - s_last > std::chrono::seconds(5)) {
                s_last = now;
                char b[256]; int o = std::snprintf(b, sizeof b, "[tcrack] shared edge points=%u cracks>1=%u max=%.1f |", s_cmp, s_bad, s_max);
                for (int a = 0; a < 3; ++a) for (int c = a; c < 3; ++c) if (s_pairCmp[a][c]) o += std::snprintf(b + o, sizeof b - o, " %d-%d:%u shared %u bad max%.0f", a, c, s_pairCmp[a][c], s_pairBad[a][c], s_pairMax[a][c]);
                std::fprintf(stderr, "%s\n", b);
            }
        }

        // The ucode spans a tile over texels 0..dim-1, so neighbours meet one texel off; span the full dim under the game's clamp.
        // A wrap mask instead bleeds the opposite edge of transition textures.
        static int32_t f5_terrain_uv_span(State* state, int32_t span) {
            static bool s_on = rs64env::on("ROGUESQ_F5_TERRAIN_FULL_UV", true);
            if (!s_on) return span;
            const LoadTile& T = state->rdp->tiles[state->rsp->textureState.tile & 7];
            const int dim = ((T.lrs - T.uls) >> 2) + 1;
            if (T.masks || T.maskt || dim < 2 || dim != ((T.lrt - T.ult) >> 2) + 1 || span != ((dim - 1) << 5)) return span;
            return dim << 5;
        }

        // 0x05 `05 05 02 xx` form (ucode overlays 0xC -> 0x24): a TERRAIN TILE quad. From the record
        // (word index = 8-byte pairs after the command, halves hi/lo):
        //   w1 = (h0,h1)  word2 = (h2,h3)          per-corner heights added to y
        //   word3..word6 = RGBA colors of corners v0,v1,v2,v3
        //   word7.lo = texcoord span s (S10.5, stored as-is)   word8 = (x, y>>4)   word9 = (z, size)
        //   corners: v0=(x,y+h0,z) v1=(x+size,y+h1,z) v2=(x,y+h2,z+size) v3=(x+size,y+h3,z+size)
        //   UVs: v0 (0,s) v1 (s,s) v2 (0,0) v3 (s,0); tris (v0,v3,v2) (v0,v1,v3), current MVP.
        // The `05 05 00 xx` form DMAs a height/color grid and tessellates it (overlays 0x14/0x18); see f5_tile_grid.
        static void f5_tile_quad(State* state, DisplayList* rec) {
            if (!f5_native_active()) return;
            static bool s_tiles = rs64env::on("ROGUESQ_F5_TILES", true);
            if (!s_tiles) return;
            const uint32_t w1 = rec[0].w1, w2 = rec[1].w0;
            const uint32_t col[4] = { rec[1].w1, rec[2].w0, rec[2].w1, rec[3].w0 };
            const uint32_t w7 = rec[3].w1, w8 = rec[4].w0, w9 = rec[4].w1;
            const int16_t h[4] = { (int16_t)(w1 >> 16), (int16_t)w1, (int16_t)(w2 >> 16), (int16_t)w2 };
            const int32_t x = (int16_t)(w8 >> 16) + s_mv_off_x, y = (int32_t)(int16_t)w8 << 4, z = (int16_t)(w9 >> 16) + s_mv_off_z, sz = (int16_t)w9;
            const int16_t s = (int16_t)f5_terrain_uv_span(state, (int16_t)(w7 & 0xFFFF));   // S10.5, stored as-is by overlay 0x24
            f5_ensure_viewport(state);
            RSP::Vertex* tmp = reinterpret_cast<RSP::Vertex*>(state->fromRDRAM(F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)));
            const int32_t px[4] = { x, x + sz, x, x + sz }, pz[4] = { z, z, z + sz, z + sz };
            const int16_t us[4] = { 0, s, 0, s }, vt[4] = { s, s, 0, 0 };
            for (int k = 0; k < 4; ++k) {
                // y is h<<4 (up to +-524k); a bare int16 cast wraps for source heights > 2047 (tall
                // high-ceiling terrain) and snaps the vertex to the bottom -> terrain holes. Saturate.
                { const int32_t yy = y + h[k]; tmp[k].y = (int16_t)(yy > 32767 ? 32767 : (yy < -32768 ? -32768 : yy)); }
                tmp[k].x = (int16_t)px[k]; tmp[k].z = (int16_t)pz[k]; tmp[k].flag = 0;
                tmp[k].s = us[k]; tmp[k].t = vt[k];
                tmp[k].color.r = (uint8_t)(col[k] >> 24); tmp[k].color.g = (uint8_t)(col[k] >> 16);
                tmp[k].color.b = (uint8_t)(col[k] >> 8);  tmp[k].color.a = (uint8_t)col[k];
            }
            state->rsp->setVertex(0x80000000u | (F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)), 4, F5_FACE_SLOT);
            f5_count_auto(state, 0);
            state->rsp->drawIndexedTri(F5_FACE_SLOT, F5_FACE_SLOT + 3, F5_FACE_SLOT + 2);
            state->rsp->drawIndexedTri(F5_FACE_SLOT, F5_FACE_SLOT + 1, F5_FACE_SLOT + 3);
            s_task_faces += 2;
            {
                float y5[25];
                for (int r = 0; r < 5; ++r) for (int c = 0; c < 5; ++c) {
                    const float u = c / 4.0f, v = r / 4.0f;
                    y5[r * 5 + c] = (float)y + (u >= v ? h[0] + (h[1] - h[0]) * u + (h[3] - h[1]) * v
                                                       : h[0] + (h[2] - h[0]) * v + (h[3] - h[2]) * u);
                }
                f5_terrain_crack_check(state, x, z, sz / 4.0f, y5, 2);
            }
        }

        // ROGUESQ_F5_TERRAIN_SUB / _SUB_FAR (1-4) subdivide a 5x5 tile; far tiles (game shift >= 1) default to the near value, as a lower one leaves T-junction hairline cracks at the LOD boundary.
        static int f5_terrain_sub(bool farTile) {
            static const int s_near = std::clamp(rs64env::integer("ROGUESQ_F5_TERRAIN_SUB", 2), 1, 4);
            static const int s_far = std::clamp(rs64env::integer("ROGUESQ_F5_TERRAIN_SUB_FAR", s_near), 1, 4);
            return farTile ? s_far : s_near;
        }

        // Bilinear upsample of a 5x5 tile (heights H above y, RGBA C, step5 world units and uvcell S10.5 per 5x5 cell) to
        // (4*sub+1)^2 vertices in 2-row strips for f5_emit_terrain_strips; raw 5x5 quads look faceted.
        static void f5_terrain_lattice(int32_t x, int32_t y, int32_t z, float step5, float uvcell, const float H[25], const float C[25][4], float hcoeff, int sub, std::vector<RSP::Vertex>& geom) {
            const int N = 4 * sub;   // cells per axis; N+1 verts per axis; 2*(N+1) <= 34 slots for S<=4
            auto emit_vertex = [&](RSP::Vertex& v, float fx, float fy) {
                int x0 = (int)fx, y0 = (int)fy; if (x0 > 3) x0 = 3; if (y0 > 3) y0 = 3;
                const float tx = fx - x0, ty = fy - y0;
                const float h = (H[y0*5+x0]*(1-tx) + H[y0*5+x0+1]*tx) * (1-ty)
                              + (H[(y0+1)*5+x0]*(1-tx) + H[(y0+1)*5+x0+1]*tx) * ty;
                v.x = (int16_t)(x + (int32_t)(fx * step5));
                { const int32_t yy = y + (int32_t)(h * hcoeff); v.y = (int16_t)(yy > 32767 ? 32767 : (yy < -32768 ? -32768 : yy)); }   // saturate, see f5_tile_quad
                v.z = (int16_t)(z + (int32_t)(fy * step5));
                v.flag = 0; v.s = (int16_t)(uvcell * fx); v.t = (int16_t)(uvcell * (4.0f - fy));
                {
                    uint8_t out[4];
                    for (int k = 0; k < 4; ++k) {
                        const float top = C[y0*5+x0][k] * (1 - tx) + C[y0*5+x0+1][k] * tx;
                        const float bot = C[(y0+1)*5+x0][k] * (1 - tx) + C[(y0+1)*5+x0+1][k] * tx;
                        const float val = top * (1 - ty) + bot * ty + 0.5f;
                        out[k] = (uint8_t)(val > 255.0f ? 255.0f : (val < 0.0f ? 0.0f : val));
                    }
                    v.color.r = out[0]; v.color.g = out[1]; v.color.b = out[2]; v.color.a = out[3];
                }
            };
            geom.resize((size_t)N * 2 * (N + 1));
            for (int rr = 0; rr < N; ++rr) {   // one 2-row strip at a time
                RSP::Vertex* strip = geom.data() + (size_t)rr * 2 * (N + 1);
                for (int cc = 0; cc <= N; ++cc) {
                    emit_vertex(strip[cc],           (float)cc / sub, (float)rr / sub);
                    emit_vertex(strip[(N + 1) + cc], (float)cc / sub, (float)(rr + 1) / sub);
                }
            }
        }

        // Emit N terrain strips (2*(N+1) verts each, laid out contiguously) exactly as the
        // inline grid loop did: one setVertex + two drawIndexedTri per strip.
        static void f5_emit_terrain_strips(State* state, const RSP::Vertex* verts, int N) {
            RSP::Vertex* tmp = reinterpret_cast<RSP::Vertex*>(
                state->fromRDRAM(F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)));
            const uint32_t base = 0x80000000u | (F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex));
            const int stripVerts = 2 * (N + 1);
            for (int rr = 0; rr < N; ++rr) {
                const RSP::Vertex* strip = verts + (size_t)rr * stripVerts;
                for (int i = 0; i < stripVerts; ++i) tmp[i] = strip[i];
                state->rsp->setVertex(base, stripVerts, F5_FACE_SLOT);
                for (int cc = 0; cc < N; ++cc) {
                    const int v0 = F5_FACE_SLOT + cc, v2 = F5_FACE_SLOT + (N + 1) + cc;
                    f5_count_auto(state, 1);
                    state->rsp->drawIndexedTri(v0, v2 + 1, v2);
                    state->rsp->drawIndexedTri(v0, v0 + 1, v2 + 1);
                }
            }
            s_task_faces += 2;
        }

        // 0x05 `05 05 00 xx` form: an N*N SIGNED-height terrain tile (HMP tile height_values, N=5 in practice).
        // rec[1].w0 -> 25 s8 heights, rec[1].w1 -> 25 RGBA8888 vertex colors (+ per-tile LOD in low bytes),
        // w7.lo = texcoord span, w8/w9 = tile x,y,z,size (same encoding as the flat tile). Heights are the
        // flat s16 heights >>4, so worldY = base + h*16. The 5x5 is
        // bilinear-subdivided to a finer mesh (ROGUESQ_F5_TERRAIN_SUB, default 2) for smooth slopes.
        static void f5_tile_grid(State* state, DisplayList* rec) {
            if (!f5_native_active()) return;
            static bool s_grid = rs64env::on("ROGUESQ_F5_TERRAIN", true);
            if (!s_grid) return;
            const uint32_t hptr = rec[1].w0 & 0x00FFFFFFu;   // N*N s8 heights
            const uint32_t cptr = rec[1].w1 & 0x00FFFFFFu;   // N*N RGBA8888 vertex colors
            // Parser overlay 0xC: byte1 = N samples per row, byte3 = height stride shift, byte2>>4 = color
            // LOD shift. Output = M*M samples, M = ((N-1)>>shift)+1, spaced `size` apart (overlay 0x10),
            // so the tile spans (M-1)*size: far tiles N=5 shift=1 size=256, near N=5 shift=0 size=128.
            const int gridN = (int)((rec[0].w0 >> 16) & 0xFF) > 1 ? (int)((rec[0].w0 >> 16) & 0xFF) : 5;
            const int shift = (int)(rec[0].w0 & 0xFF) & 7;
            const int M = ((gridN - 1) >> shift) + 1;
            const uint32_t w7 = rec[3].w1, w8 = rec[4].w0, w9 = rec[4].w1;
            const int32_t x = (int16_t)(w8 >> 16) + s_mv_off_x, y = (int32_t)(int16_t)w8 << 4, z = (int16_t)(w9 >> 16) + s_mv_off_z, sz = (int16_t)w9;
            // Overlay 0x10: s += w7.lo per sample along x, t = w7.lo*(M-1) - w7.lo*j along z (S10.5, no scale).
            const int16_t s = (int16_t)(w7 & 0xFFFF);
            const float span = (float)((M - 1) * sz);          // tile extent in world units
            const float step5 = span / 4.0f;                    // world units per 5x5-space cell
            const float uvcell = (float)f5_terrain_uv_span(state, (int32_t)s * (M - 1)) / 4.0f;   // S10.5 per 5x5-space cell
            const uint8_t* ram = state->RDRAM;
            // Grid heights are s8 samples; the pools below hold them <<4 (world units, as overlay 0x0C).
            const float hcoeff = 1.0f;
            f5_ensure_viewport(state);
            // Heights and colors follow the ucode (overlays 0x0C parse, 0x14 row seams, 0x18 column seams,
            // 0x10 interior), in its fixed point, so tiles sharing an edge produce identical vertices.
            // Pools are M*M, row j along z, column i along x; heights are s8<<4 (world units).
            auto clamp16 = [](int64_t v) -> int32_t { return (int32_t)(v > 32767 ? 32767 : (v < -32768 ? -32768 : v)); };
            auto mean2 = [](int32_t a, int32_t b) -> int32_t { return (a + b) >> 1; };
            // acc = a*(0x10000-f) + b*f; returns h blended toward acc>>16 by w (0.16), as vmudl/vmadm.
            auto morph = [&](int64_t acc, int32_t h, uint32_t w) -> int32_t {
                const int64_t hi = clamp16(acc >> 16), lo = acc & 0xFFFF;
                int64_t a2 = ((lo * (int64_t)w) >> 16) + hi * (int64_t)w;
                a2 += (int64_t)h * (int64_t)((0x10000u - w) & 0xFFFFu);
                return clamp16(a2 >> 16);
            };
            const int stride = 1 << shift;
            // Channel 0 = height, 1..4 = RGBA; every seam/interior step applies to all five alike.
            int32_t P[5][5][5] = {};
            for (int j = 0; j < M && j < 5; ++j) for (int i = 0; i < M && i < 5; ++i)
                P[j][i][0] = (int32_t)(int8_t)ram[(hptr + (uint32_t)((j * stride) * gridN + i * stride)) ^ 3] << 4;
            {
                // Colors: an Mc*Mc source at LOD shift L; lattice points between source samples take the
                // mean of the two (or main-diagonal) neighbours (overlay 0x0C 1E5C..1F58).
                const int L = (int)((rec[0].w0 >> 12) & 0xF);
                const int d = L - shift;
                const int cstep = d >= 0 ? (0x100 >> d) : (0x100 << -d);
                const int cmask = d >= 0 ? (1 << d) - 1 : 0;
                const int Mc = ((gridN - 1) >> L) + 1;
                auto src = [&](int idx, int ch) -> int32_t { return (int32_t)ram[(cptr + (uint32_t)idx * 4u + (uint32_t)ch) ^ 3]; };
                for (int j = 0; j < M && j < 5; ++j) for (int i = 0; i < M && i < 5; ++i) {
                    const int idx = ((j * cstep) >> 8) * Mc + ((i * cstep) >> 8);
                    const bool mi = (i & cmask) != 0, mj = (j & cmask) != 0;
                    for (int ch = 0; ch < 4; ++ch)
                        P[j][i][1 + ch] = (mi || mj) ? mean2(src(idx, ch), src(idx + (mi ? 1 : 0) + (mj ? Mc : 0), ch)) : src(idx, ch);
                }
            }
            // Edge seams: rows (z-min +6/+0x1A, z-max +7/+0x1C), then columns (x-min +4/+0x16, x-max +5/+0x18).
            // Neighbour byte != this tile's LOD: odd samples -> mean of their neighbours, then toward the
            // 4-sample-span line by w. Equal and w != 0: odd samples morph toward their neighbours' midpoint.
            // The game sends the coarser tile down "equal" and the finer down "differs" with the coarser
            // tile's w, so a shared edge moves in lockstep on both sides.
            static bool s_seam = rs64env::on("ROGUESQ_F5_TERRAIN_SEAMS", true);
            const uint32_t nbw = rec[0].w1;
            const int nbXmin = (int)((nbw >> 24) & 0xFF), nbXmax = (int)((nbw >> 16) & 0xFF);
            const int nbZmin = (int)((nbw >> 8) & 0xFF), nbZmax = (int)(nbw & 0xFF);
            const uint32_t wXmin = rec[2].w1 & 0xFFFFu, wXmax = (rec[3].w0 >> 16) & 0xFFFFu;
            const uint32_t wZmin = rec[3].w0 & 0xFFFFu, wZmax = (rec[3].w1 >> 16) & 0xFFFFu;
            const uint32_t wInterior = (rec[2].w1 >> 16) & 0xFFFFu;
            bool differs[4] = {};   // 0 z-min row, 1 z-max row, 2 x-min column, 3 x-max column
            auto seam = [&](int e, int nb, uint32_t w) {
                auto E = [&](int k, int ch) -> int32_t& {
                    return e == 0 ? P[0][k][ch] : e == 1 ? P[M - 1][k][ch] : e == 2 ? P[k][0][ch] : P[k][M - 1][ch]; };
                for (int ch = 0; ch < 5; ++ch) {
                    if (nb != shift) {
                        for (int k = 1; k < M - 1; k += 2) E(k, ch) = mean2(E(k - 1, ch), E(k + 1, ch));
                        if (w != 0 && M >= 5) {
                            for (int k = 1; k < M - 1; ++k) {
                                if ((k & 3) == 0) continue;
                                const int64_t f = (int64_t)(k & 3) << 14;
                                const int k0 = k & ~3;
                                E(k, ch) = morph((int64_t)E(k0, ch) * (0x10000 - f) + (int64_t)E(k0 + 4, ch) * f, E(k, ch), w);
                            }
                        }
                    } else if (w != 0) {
                        for (int k = 1; k < M - 1; k += 2)
                            E(k, ch) = morph((int64_t)E(k - 1, ch) * 0x8000 + (int64_t)E(k + 1, ch) * 0x8000, E(k, ch), w);
                    }
                }
                differs[e] = nb != shift;
            };
            if (s_seam && M >= 3) {
                seam(0, nbZmin, wZmin); seam(1, nbZmax, wZmax);
                seam(2, nbXmin, wXmin); seam(3, nbXmax, wXmax);
            }
            // Interior geomorph (+0x14, the tile's own weight): points with an odd row or column move toward
            // the mean of their horizontal, vertical or main-diagonal neighbours. Runs after the edges.
            if (wInterior != 0 && M >= 3) {
                const int64_t half = wInterior >> 1, inv = (0x10000u - wInterior) & 0xFFFFu;
                for (int j = 1; j <= M - 2; ++j) for (int i = 1; i <= M - 2; ++i) {
                    if (!(i & 1) && !(j & 1)) continue;
                    const int dj = j & 1, di = i & 1;
                    for (int ch = 0; ch < 5; ++ch) {
                        const int64_t a = P[j - dj][i - di][ch], b = P[j + dj][i + di][ch];
                        P[j][i][ch] = clamp16(((a + b) * half + (int64_t)P[j][i][ch] * inv) >> 16);
                    }
                }
            }
            // Lattice for the mesh (float, 5x5). An M=3 pool fills the in-between points by the same
            // horizontal/vertical/main-diagonal midpoints, so a fully morphed M=5 tile and an M=3 tile
            // give the same lattice. On an edge whose neighbour is coarser, odd points sit exactly on the
            // coarse segment (the ucode's crack slivers cover that rounding gap instead).
            float Lt[5][5][5];
            for (int r = 0; r < 5; ++r) for (int c = 0; c < 5; ++c) for (int ch = 0; ch < 5; ++ch) {
                if (M >= 5) { Lt[r][c][ch] = (float)P[r][c][ch]; continue; }
                const int r0 = r >> 1, c0 = c >> 1;
                const int r1 = (r & 1) ? r0 + 1 : r0, c1 = (c & 1) ? c0 + 1 : c0;
                Lt[r][c][ch] = 0.5f * ((float)P[r0][c0][ch] + (float)P[r1][c1][ch]);
            }
            for (int e = 0; e < 4; ++e) {
                if (!differs[e]) continue;
                for (int k = 1; k < 4; k += 2) for (int ch = 0; ch < 5; ++ch) {
                    float* p = e == 0 ? &Lt[0][k][ch] : e == 1 ? &Lt[4][k][ch] : e == 2 ? &Lt[k][0][ch] : &Lt[k][4][ch];
                    const float* a = e == 0 ? &Lt[0][k - 1][ch] : e == 1 ? &Lt[4][k - 1][ch] : e == 2 ? &Lt[k - 1][0][ch] : &Lt[k - 1][4][ch];
                    const float* b = e == 0 ? &Lt[0][k + 1][ch] : e == 1 ? &Lt[4][k + 1][ch] : e == 2 ? &Lt[k + 1][0][ch] : &Lt[k + 1][4][ch];
                    *p = 0.5f * (*a + *b);
                }
            }
            float H[25];
            float C[25][4];
            for (int r = 0; r < 5; ++r) for (int c = 0; c < 5; ++c) {
                H[r * 5 + c] = Lt[r][c][0];
                for (int ch = 0; ch < 4; ++ch) C[r * 5 + c][ch] = Lt[r][c][1 + ch];
            }
            // ROGUESQ_LOG_GFX_TASK: trace near-LOD (shift 0) and blended tiles to catch transition garbage.
            { static bool s_lg = rs64env::on("ROGUESQ_LOG_GFX_TASK", false); static int s_n = 0;
              const uint32_t w5 = rec[2].w1 & 0xFFFF, w6 = rec[3].w0 & 0xFFFF;
              bool blank = true; for (int k = 0; k < 25 && blank; ++k) blank = (H[k] == 0.0f);
              if (s_lg && (shift == 0 || w5 || w6 || blank) && ++s_n <= 600) {
                  int hmin = 127, hmax = -128; for (int k = 0; k < 25; ++k) { if (H[k] < hmin) hmin = H[k]; if (H[k] > hmax) hmax = H[k]; }
                  std::fprintf(stderr, "[f5-tile] task=%llu x=%d y=%d z=%d size=%d N=%d shift=%d w5=%04X w6=%04X hptr=%06X h=[%d,%d] blank=%d" "\n",
                      (unsigned long long)state->displayListCounter, x, y, z, sz, gridN, shift, w5, w6, hptr, hmin, hmax, (int)blank); std::fflush(stderr); } }
            {
                float y5[25];
                for (int k = 0; k < 25; ++k) y5[k] = (float)y + H[k] * hcoeff;
                f5_terrain_crack_check(state, x, z, step5, y5, shift);
            }
            const int s_sub = f5_terrain_sub(shift != 0);
            const int N = 4 * s_sub;
            std::vector<RSP::Vertex> geom;
            f5_terrain_lattice(x, y, z, step5, uvcell, H, C, hcoeff, s_sub, geom);
            // ROGUESQ_LOG_RT_LIGHTS with shadows: an unmorphed near tile must match the static caster mesh vertex for vertex.
            if (rs64lights::config().shadows && rs64lights::config().log && (shift == 0) && (gridN == 5) && (wInterior == 0) && ((wXmin | wXmax | wZmin | wZmax) == 0) && (nbXmin == shift) && (nbXmax == shift) && (nbZmin == shift) && (nbZmax == shift)) {
                static uint32_t s_chk = 0;
                if ((++s_chk % 500) == 1) {
                    int8_t raw[25];
                    for (int k = 0; k < 25; ++k) {
                        raw[k] = (int8_t)ram[(hptr + (uint32_t)k) ^ 3];
                    }
                    thread_local std::vector<float> tp;
                    thread_local std::vector<uint32_t> tix;
                    tp.clear();
                    tix.clear();
                    rs64lights::terrainTileMesh(raw, s_sub, x, z, hcoeff, tp, tix);
                    int bad = 0;
                    for (int rr = 0; rr <= N; ++rr) {
                        for (int cc = 0; cc <= N; ++cc) {
                            const RSP::Vertex& v = (rr < N) ? geom[(size_t)rr * 2 * (N + 1) + cc] : geom[(size_t)(N - 1) * 2 * (N + 1) + (N + 1) + cc];
                            const float* q = &tp[((size_t)rr * (N + 1) + cc) * 3];
                            bad += ((q[0] != (float)v.x) || (q[1] != (float)(v.y - y)) || (q[2] != (float)v.z)) ? 1 : 0;
                        }
                    }
                    std::fprintf(stderr, "[rt-terrain] tile check: base_y=%d verts=%d mismatch=%d\n", y, (N + 1) * (N + 1), bad);
                }
            }
            f5_emit_terrain_strips(state, geom.data(), N);
        }

        // The cell's 25 vertex colours: the ported static ones plus the record's brightening over them, read where the ucode reads the record's
        // colours as-is and interpolated in between. The record is brighter where the game lit the cell with runtime lights (the lit pool,
        // unpackGridVertexBytes 0x8004B644); returns whether it was. ROGUESQ_F5_STATIC_TERRAIN_CHECK=1 logs sample totals every 300 tasks.
        static bool f5_static_record_colors(State* state, const DisplayList* rec, const uint8_t* colors, bool flat, float C[25][4]) {
            static const bool s_log = rs64env::on("ROGUESQ_F5_STATIC_TERRAIN_CHECK", false);
            static uint64_t s_task = ~0ull;
            static uint32_t s_tasks = 0, s_same = 0, s_diff = 0;
            if (s_log && (state->displayListCounter != s_task)) {
                s_task = state->displayListCounter;
                if ((++s_tasks % 300) == 0) {
                    std::fprintf(stderr, "[static-terrain] check: samples same=%u diff=%u\n", s_same, s_diff);
                }
            }
            for (int k = 0; k < 25; ++k) {
                for (int ch = 0; ch < 3; ++ch) {
                    C[k][ch] = colors[k * 3 + ch];
                }
                C[k][3] = 255.0f;
            }
            float D[25][3] = {};
            int st = 4;
            bool lit = false;
            auto note = [&](int k, uint32_t rgba) {
                for (int ch = 0; ch < 3; ++ch) {
                    D[k][ch] = (float)((rgba >> (24 - 8 * ch)) & 0xFF) - C[k][ch];
                }

                ((D[k][0] == 0.0f) && (D[k][1] == 0.0f) && (D[k][2] == 0.0f) ? s_same : s_diff) += 1;

                // Lights only add: a record darker than the port is missing a lamp the game unlinked far from the player, so keep the port there.
                for (int ch = 0; ch < 3; ++ch) {
                    D[k][ch] = std::max(D[k][ch], 0.0f);
                    lit = lit || (D[k][ch] != 0.0f);
                }
            };
            if (flat) {
                note(0, rec[1].w1);
                note(4, rec[2].w0);
                note(20, rec[2].w1);
                note(24, rec[3].w0);
            }
            else {
                const uint8_t* ram = state->RDRAM;
                const uint32_t cptr = rec[1].w1;
                const int shift = (int)(rec[0].w0 & 0xFF) & 7;
                const int L = (int)((rec[0].w0 >> 12) & 0xF);
                const int Mc = (4 >> L) + 1;
                const int d = L - shift;
                const int cstep = (d >= 0) ? (0x100 >> d) : (0x100 << -d);
                if ((shift > 2) || (L > 2) || !f5_host_vaddr_ok(cptr, Mc * Mc * 4)) {
                    return false;
                }
                // f5_tile_grid's colour fetch: lattice point (i, j) sits at 5x5 sample (i, j) << shift and reads the record as-is where (i, j) & cmask == 0.
                st = 1 << std::max(L, shift);
                for (int py = 0; py <= 4; py += st) {
                    for (int px = 0; px <= 4; px += st) {
                        const int i = px >> shift, j = py >> shift;
                        const uint32_t g = cptr + (uint32_t)((((j * cstep) >> 8) * Mc + ((i * cstep) >> 8)) * 4);
                        note(py * 5 + px, rd_be_u32(ram, g));
                    }
                }
            }
            if (!lit) {
                return false;
            }
            for (int k = 0; k < 25; ++k) {
                const int px = k % 5, py = k / 5;
                const int x0 = std::min((px / st) * st, 4 - st), y0 = std::min((py / st) * st, 4 - st);
                const float tx = float(px - x0) / st, ty = float(py - y0) / st;
                for (int ch = 0; ch < 3; ++ch) {
                    const float top = D[y0 * 5 + x0][ch] * (1 - tx) + D[y0 * 5 + x0 + st][ch] * tx;
                    const float bot = D[(y0 + st) * 5 + x0][ch] * (1 - tx) + D[(y0 + st) * 5 + x0 + st][ch] * tx;
                    C[k][ch] = std::clamp(C[k][ch] + top * (1 - ty) + bot * ty, 0.0f, 255.0f);
                }
            }
            return true;
        }

        // Records sit at (cell - origin) * 512; the terrain root node's whole-number translation (+0x40/+0x48) is origin * 2. Without it, a heightfield
        // record whose tile only one cell uses gives the origin; else the cell under the camera (+0x10) with 0.25 hysteresis, since the game's lags.
        static void f5_terrain_origin(State* state, const DisplayList* rec, bool flat, const rs64lights::TerrainMap& m, uint32_t camPtr, int32_t& ox, int32_t& oz) {
            static int32_t s_ox = 0, s_oz = 0;
            static bool s_haveOrigin = false;
            static uint64_t s_originTask = ~0ull;
            static bool s_lagOrigin = false;
            const uint8_t* ram = state->RDRAM;
            if (state->displayListCounter != s_originTask) {
                s_originTask = state->displayListCounter;
                auto pick = [](float c, int32_t prev, bool have) {
                    const int32_t lo = (int32_t)std::floor(c - 0.25f), hi = (int32_t)std::floor(c + 0.25f);
                    return (have && (prev >= lo) && (prev <= hi)) ? prev : (int32_t)std::floor(c);
                };
                // On a frame whose root transform still has the previous grid (s_root_lag), the origin is the previous frame's node position.
                static float s_prevRootX = 0.0f, s_prevRootZ = 0.0f;
                static bool s_havePrevRoot = false;
                s_lagOrigin = false;
                if (s_root_valid) {
                    const bool lag = s_havePrevRoot && s_root_lag && (s_root_lag_task == state->displayListCounter);
                    s_lagOrigin = lag;
                    s_ox = (int32_t)std::floor((lag ? s_prevRootX : s_root_x) * 0.5f);
                    s_oz = (int32_t)std::floor((lag ? s_prevRootZ : s_root_z) * 0.5f);
                    s_prevRootX = s_root_x;
                    s_prevRootZ = s_root_z;
                    s_havePrevRoot = true;
                }
                else {
                    s_havePrevRoot = false;
                    s_ox = pick(rd_be_f32(ram, camPtr + 0x10) * 0.5f, s_ox, s_haveOrigin);
                    s_oz = pick(rd_be_f32(ram, camPtr + 0x18) * 0.5f, s_oz, s_haveOrigin);
                }
                s_haveOrigin = true;
            }
            const int32_t rx = (int16_t)(rec[4].w0 >> 16), rz = (int16_t)(rec[4].w1 >> 16);
            // A record of a unique tile gives the grid the root transform is in (records lag the node with it). Not on a lag frame: the origin and the
            // anchor's offset are both kept in the previous grid there, and a tile's new-grid origin put the whole map a cell off for that frame.
            if (!flat && !s_lagOrigin && (rx % rs64lights::TerrainTileSpan == 0) && (rz % rs64lights::TerrainTileSpan == 0)) {
                const int64_t rel = (int64_t)rec[1].w0 - 5 - (int64_t)s_terrain_tab;
                const int64_t t = rel / 0x1E;
                if ((rel >= 0) && (rel % 0x1E == 0) && (t < (int64_t)m.tileCell.size()) && (m.tileCell[t] >= 0)) {
                    const int32_t ex = m.tileCell[t] % (int32_t)m.width - rx / rs64lights::TerrainTileSpan;
                    const int32_t ez = m.tileCell[t] / (int32_t)m.width - rz / rs64lights::TerrainTileSpan;
                    static const bool s_check = rs64env::on("ROGUESQ_F5_STATIC_TERRAIN_CHECK", false);
                    static uint64_t s_mismatchTask = ~0ull;
                    if (s_check && ((ex != s_ox) || (ez != s_oz)) && (s_mismatchTask != state->displayListCounter)) {
                        s_mismatchTask = state->displayListCounter;
                        std::fprintf(stderr, "[static-terrain] origin fix %d,%d -> %d,%d cam %.3f,%.3f root %.1f,%.1f task %llu\n", s_ox, s_oz, ex, ez,
                            rd_be_f32(ram, camPtr + 0x10) * 0.5f, rd_be_f32(ram, camPtr + 0x18) * 0.5f, s_root_x, s_root_z, (unsigned long long)state->displayListCounter);
                    }
                    s_ox = ex;
                    s_oz = ez;
                }
            }
            ox = s_ox;
            oz = s_oz;
        }

        // A terrain record's map cell (records sit at (cell - origin) * 512), checked by its heights: a water or shore cell, whose heights
        // animate, or a wrong origin fails the check.
        enum F5RecordCell { F5RecordOk, F5RecordShape, F5RecordOutside, F5RecordMissing, F5RecordHeights };
        static F5RecordCell f5_terrain_record_cell(const uint8_t* ram, const DisplayList* rec, bool flat, const rs64lights::TerrainMap& m, int32_t ox, int32_t oz, size_t& cell) {
            const int32_t rx = (int16_t)(rec[4].w0 >> 16), rz = (int16_t)(rec[4].w1 >> 16), sz = (int16_t)rec[4].w1;
            const int gridN = (int)((rec[0].w0 >> 16) & 0xFF);
            const int shift = (int)(rec[0].w0 & 0xFF) & 7;
            const int M = flat ? 2 : ((gridN - 1) >> shift) + 1;
            if ((!flat && (gridN != 5)) || ((M - 1) * sz != rs64lights::TerrainTileSpan) || (rx % rs64lights::TerrainTileSpan) || (rz % rs64lights::TerrainTileSpan)) {
                return F5RecordShape;
            }
            const int32_t col = ox + rx / rs64lights::TerrainTileSpan, row = oz + rz / rs64lights::TerrainTileSpan;
            if ((col < 0) || (row < 0) || (col >= (int32_t)m.width) || (row >= (int32_t)m.height)) {
                return F5RecordOutside;
            }
            cell = size_t(row) * m.width + size_t(col);
            if (!m.present[cell]) {
                return F5RecordMissing;
            }
            const int8_t* h = &m.heights[cell * 25];
            if (flat) {
                const int32_t y = (int32_t)(int16_t)rec[4].w0 << 4;
                const int32_t fh[4] = { (int16_t)(rec[0].w1 >> 16), (int16_t)rec[0].w1, (int16_t)(rec[1].w0 >> 16), (int16_t)rec[1].w0 };
                static const int kCorner[4] = { 0, 4, 20, 24 };
                for (int k = 0; k < 4; ++k) {
                    if (y + fh[k] != ((int32_t)h[kCorner[k]] << 4)) {
                        return F5RecordHeights;
                    }
                }
                return F5RecordOk;
            }
            const uint32_t hptr = rec[1].w0;
            if (!f5_vaddr_ok(hptr, 25)) {
                return F5RecordHeights;
            }
            for (int k = 0; k < 25; ++k) {
                if ((int8_t)ram[((hptr + k) & 0x00FFFFFFu) ^ 3] != h[k]) {
                    return F5RecordHeights;
                }
            }
            return F5RecordOk;
        }

        // Draws a terrain record's map cell from the HMP map (full 5x5 detail, ported game lighting) in place of the record. False leaves the
        // record to the usual path: no map, a cell outside it, or a water/shore cell whose heights are not the static tile's.
        static uint64_t s_static_task = ~0ull;
        static bool s_static_map = false;
        static bool f5_static_terrain_tile(State* state, DisplayList* rec, bool flat) {
            if ((f5_static_terrain_mode() != 2) || !f5_native_active()) {
                return false;
            }
            if (state->displayListCounter != s_static_task) {
                s_static_task = state->displayListCounter;
                s_static_map = f5_refresh_terrain_map(state);
            }
            // ROGUESQ_F5_STATIC_TERRAIN_CHECK also counts replaced records and why the rest fell back, every 300 tasks.
            enum { Replaced, NoMap, NoCamera, Shape, Outside, Missing, Heights, Lit, Reasons };
            static const bool s_count = rs64env::on("ROGUESQ_F5_STATIC_TERRAIN_CHECK", false);
            static uint32_t s_counts[Reasons] = {};
            static uint64_t s_countTask = ~0ull;
            static uint32_t s_countTasks = 0;
            if (s_count && (state->displayListCounter != s_countTask)) {
                s_countTask = state->displayListCounter;
                if ((++s_countTasks % 300) == 0) {
                    std::fprintf(stderr, "[static-terrain] records: replaced=%u nomap=%u nocam=%u shape=%u outside=%u missing=%u heights=%u lit=%u\n",
                        s_counts[Replaced], s_counts[NoMap], s_counts[NoCamera], s_counts[Shape], s_counts[Outside], s_counts[Missing], s_counts[Heights], s_counts[Lit]);
                }
            }
            auto result = [](int reason) {
                ++s_counts[reason];
                return reason == Replaced;
            };
            if (!s_static_map || !s_terrain_map || s_terrain_map->colors.empty()) {
                return result(NoMap);
            }
            const rs64lights::TerrainMap& m = *s_terrain_map;
            const uint8_t* ram = state->RDRAM;
            const uint32_t camPtr = rd_be_u32(ram, 0x80138D1Cu);
            if (!f5_host_vaddr_ok(camPtr, 0x13C)) {
                return result(NoCamera);
            }
            const int32_t rx = (int16_t)(rec[4].w0 >> 16), rz = (int16_t)(rec[4].w1 >> 16);
            int32_t ox, oz;
            f5_terrain_origin(state, rec, flat, m, camPtr, ox, oz);
            size_t cell = 0;
            switch (f5_terrain_record_cell(ram, rec, flat, m, ox, oz, cell)) {
            case F5RecordShape:
                return result(Shape);
            case F5RecordOutside:
                return result(Outside);
            case F5RecordMissing:
                return result(Missing);
            case F5RecordHeights:
                return result(Heights);
            default:
                break;
            }
            const int8_t* h = &m.heights[cell * 25];
            const int shift = (int)(rec[0].w0 & 0xFF) & 7;
            const int M = flat ? 2 : (((int)((rec[0].w0 >> 16) & 0xFF) - 1) >> shift) + 1;
            float C[25][4];
            const bool lit = f5_static_record_colors(state, rec, &m.colors[cell * 75], flat, C);
            float H[25];
            for (int k = 0; k < 25; ++k) {
                H[k] = (float)((int32_t)h[k] << 4);
            }
            const int32_t s = (int16_t)(rec[3].w1 & 0xFFFF);
            const float uvcell = (float)f5_terrain_uv_span(state, s * (M - 1)) / 4.0f;
            const int sub = f5_terrain_sub(flat || (shift != 0));
            std::vector<RSP::Vertex> geom;
            f5_ensure_viewport(state);
            f5_terrain_lattice(rx + s_mv_off_x, 0, rz + s_mv_off_z, rs64lights::TerrainTileSpan / 4.0f, uvcell, H, C, m.heightScale, sub, geom);
            f5_emit_terrain_strips(state, geom.data(), 4 * sub);
            if (lit) {
                ++s_counts[Lit];
            }
            return result(Replaced);
        }

        // ROGUESQ_F5_STATIC_TERRAIN=1: terrain records are dropped. The first one of a workload emits a zero-area anchor triangle with its texture and
        // render state, its own game call, for which RT64 builds the pipeline, scissor, screen mapping and transforms; FramebufferRenderer draws the
        // whole map there. Later records only refine the origin. False leaves the record to the usual path (no map yet, or the anchor was dropped).
        // The pass itself (renderer + RS64Terrain shaders): RS64 docs/engine/rendering-and-ray-tracing.md#terrain-renderers.
        static bool f5_terrain_pass_record(State* state, DisplayList* rec, bool flat)
        {

            // A task drawn over a 2D backdrop (the N64 logo) shows no land: the backdrop covers it on N64, and wider views or a turned head would reveal it.
            if (s_backdrop_task == state->displayListCounter)
            {
                return true;
            }

            if ((f5_static_terrain_mode() != 1) || !f5_native_active())
            {
                return false;
            }

            if (state->displayListCounter != s_static_task) {
                s_static_task = state->displayListCounter;
                s_static_map = f5_refresh_terrain_map(state);
            }

            const uint32_t camPtr = rd_be_u32(state->RDRAM, 0x80138D1Cu);

            if (!s_static_map || !s_terrain_map || s_terrain_map->colors.empty() || !f5_host_vaddr_ok(camPtr, 0x13C))
            {
                return false;
            }

            Workload& wl = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor];
            rs64lights::TerrainPassFrame& pass = wl.rs64TerrainPass;
            pass.fogClip = rs64_terrain_fog_clip() != 0;
            int32_t ox;
            int32_t oz;

            f5_terrain_origin(state, rec, flat, *s_terrain_map, camPtr, ox, oz);

            // The game lights its records with every level and runtime light (lava glow, explosions); hand those colours to the pass for this cell.
            size_t cell = 0;
            const F5RecordCell recCell = f5_terrain_record_cell(state->RDRAM, rec, flat, *s_terrain_map, ox, oz, cell);

            if (recCell == F5RecordOk)
            {
                float C[25][4];

                f5_static_record_colors(state, rec, &s_terrain_map->colors[cell * 75], flat, C);

                rs64lights::TerrainCellColors& hc = pass.harvest.emplace_back();
                hc.cell = uint32_t(cell);

                const uint8_t* lit = &s_terrain_map->colors[cell * 75];

                for (int k = 0; k < 25; ++k) {
                    for (int ch = 0; ch < 3; ++ch) {
                        hc.rgb[k * 3 + ch] = uint8_t(C[k][ch] + 0.5f);
                        pass.drawnLight += C[k][ch];
                        pass.mapLight += lit[k * 3 + ch];
                    }
                }
            }

            if (pass.anchorCall == UINT32_MAX)
            {
                state->flush();

                const uint32_t calls = wl.gameCallCount;
                int32_t x = (int16_t)(rec[4].w0 >> 16) + s_mv_off_x;
                int32_t z = (int16_t)(rec[4].w1 >> 16) + s_mv_off_z;
                int32_t y = std::clamp((int32_t)(int16_t)rec[4].w0 << 4, -32768, 32767);

                f5_ensure_viewport(state);

                // At the record's corner the anchor was often off screen and clipped (no call), and the record fell back to the game's own terrain draw,
                // over the map. The screen centre at mid depth, in this record's model space, is always in view; the corner only if that leaves int16.
                const hlslpp::float4x4 anchorProj = state->rsp->viewProjMatrixStack[state->rsp->projectionMatrixStackSize - 1];
                const auto &anchorVp = state->rsp->viewportStack[state->rsp->viewportStackSize - 1];
                const hlslpp::float4x4& anchorModel = state->rsp->modelMatrixStack[state->rsp->modelMatrixStackSize - 1];

                if (std::fabs((float)anchorVp.scale.z) > 1e-6f)
                {
                    const float nz = (0.5f - (float)anchorVp.translate.z) / (float)anchorVp.scale.z;
                    const hlslpp::float4 c = hlslpp::mul(hlslpp::float4(0.0f, 0.0f, nz, 1.0f), hlslpp::inverse(anchorProj));

                    if (std::fabs((float)c.w) > 1e-12f)
                    {
                        const hlslpp::float4 p = hlslpp::mul(hlslpp::float4((float)c.x / (float)c.w, (float)c.y / (float)c.w, (float)c.z / (float)c.w, 1.0f), hlslpp::inverse(anchorModel));
                        const float px = std::round((float)p.x);
                        const float py = std::round((float)p.y);
                        const float pz = std::round((float)p.z);

                        if (std::isfinite(px) && std::isfinite(py) && std::isfinite(pz) && (std::fabs(px) < 32767.0f) && (std::fabs(py) < 32767.0f) && (std::fabs(pz) < 32767.0f))
                        {
                            x = (int32_t)px;
                            y = (int32_t)py;
                            z = (int32_t)pz;
                        }
                    }
                }

                RSP::Vertex* tmp = reinterpret_cast<RSP::Vertex*>(state->fromRDRAM(F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)));

                for (int k = 0; k < 3; ++k)
                {
                    tmp[k] = {};
                    tmp[k].x = (int16_t)x;
                    tmp[k].y = (int16_t)y;
                    tmp[k].z = (int16_t)z;
                    tmp[k].color.r = tmp[k].color.g = tmp[k].color.b = tmp[k].color.a = 0xFF;
                }

                static int32_t s_lastShiftX = INT32_MIN;
                static int32_t s_lastShiftZ = INT32_MIN;
                const int32_t shiftX = ox * rs64lights::TerrainTileSpan - s_mv_off_x;
                const int32_t shiftZ = oz * rs64lights::TerrainTileSpan - s_mv_off_z;

                if (((shiftX != s_lastShiftX) || (shiftZ != s_lastShiftZ)) && (s_rebase_task != state->displayListCounter))
                {
                    s_anchor_gen = (s_anchor_gen + 1) & 0xFu;
                }

                s_lastShiftX = shiftX;
                s_lastShiftZ = shiftZ;

                // The map's own interpolation id: under the terrain root's id it went unpaired whenever that id changed generation.
                state->rsp->matrixId(f5_terrain_anchor_id(), /*push*/true, /*proj*/false, /*decompose*/true,
                    G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE,
                    G_EX_COMPONENT_SKIP, G_EX_COMPONENT_SKIP, G_EX_COMPONENT_AUTO, G_EX_COMPONENT_AUTO,
                    G_EX_ORDER_LINEAR, G_EX_ASPECT_AUTO, G_EX_EDIT_NONE, /*idIsAddress*/false, /*editGroup*/false);

                state->rsp->modelViewProjChanged = true;
                state->rsp->setVertex(0x80000000u | (F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)), 3, F5_FACE_SLOT);
                state->rsp->drawIndexedTri(F5_FACE_SLOT, F5_FACE_SLOT + 1, F5_FACE_SLOT + 2);
                state->flush();
                state->rsp->popMatrixId(1, false);
                state->rsp->modelViewProjChanged = true;

                if (wl.gameCallCount != calls + 1)
                {
                    // ROGUESQ_F5_STATIC_TERRAIN_CHECK: the anchor merged into another call, so this record falls back to the game's own terrain draw.
                    static const bool s_checkMiss = rs64env::on("ROGUESQ_F5_STATIC_TERRAIN_CHECK", false);

                    if (s_checkMiss) {
                        std::fprintf(stderr, "[static-terrain] anchor not its own call (calls %u -> %u) task %llu\n", calls, wl.gameCallCount, (unsigned long long)state->displayListCounter);
                    }

                    return false;
                }

                pass.anchorCall = wl.gameCallCount - 1;
                pass.map = s_terrain_map;

                // The anchor's transform carries this load's regrid offset; other models' loads between later records reset s_mv_off.
                pass.offsetX = s_mv_off_x;
                pass.offsetZ = s_mv_off_z;

                // The map covers what the records did: present and write back the whole scissor.
                FramebufferPair& fbPair = wl.fbPairs[wl.currentFramebufferPairIndex()];
                const FixedRect& sc = state->rdp->scissorRectStack[state->rdp->scissorStackSize - 1];

                if (!sc.isNull()) {
                    fbPair.scissorRect.merge(sc);
                    fbPair.drawColorRect.merge(sc);
                    fbPair.drawDepthRect.merge(sc);
                }
            }

            // The water level [0x801375C0]: water (flag 0x08) and shore (0x10) cells are drawn flat at it, without the game's wave tiles.
            pass.waterLevel = (int32_t)rd_be_u32(state->RDRAM, 0x801375C0u);

            // Missions and cutscenes advance the game clock [0x80130BA4] by each frame's time, which keeps the animations at their speed at any frame
            // rate; menus (the briefing hologram) and the pause screen don't, and step at 30 Hz of wall time (one tick per task ran faster above 30 fps).
            static uint64_t s_lastTask = 0;
            static uint32_t s_lastClock = 0;
            static double s_ticks = 0.0;
            static auto s_lastWall = std::chrono::steady_clock::now();
            const auto wall = std::chrono::steady_clock::now();
            const uint32_t clockBits = rd_be_u32(state->RDRAM, 0x80130BA4u);
            float clock;
            float lastClock;

            std::memcpy(&clock, &clockBits, sizeof(clock));
            std::memcpy(&lastClock, &s_lastClock, sizeof(lastClock));

            const uint64_t task = state->displayListCounter;

            if ((clock > lastClock) && (clock - lastClock < 1.0f)) {
                s_ticks += double(clock - lastClock) * 30.0;
            }
            else if (task > s_lastTask)
            {
                s_ticks += std::min(std::chrono::duration<double>(wall - s_lastWall).count() * 30.0, 30.0);
            }

            s_lastWall = wall;
            s_lastTask = task;
            s_lastClock = clockBits;
            pass.task = uint64_t(s_ticks);
            pass.originX = ox;
            pass.originZ = oz;
            wl.rs64Terrain.exact = true;
            wl.rs64Terrain.exactX = ox * rs64lights::TerrainTileSpan - pass.offsetX;
            wl.rs64Terrain.exactZ = oz * rs64lights::TerrainTileSpan - pass.offsetZ;

            // ROGUESQ_F5_STATIC_TERRAIN_CHECK: across a grid re-center, origin * 512 - offset stays put when the regrid compensation keeps the map still.
            static const bool s_check = rs64env::on("ROGUESQ_F5_STATIC_TERRAIN_CHECK", false);
            static uint64_t s_offTask = ~0ull;

            if (s_check && ((s_mv_off_x != pass.offsetX) || (s_mv_off_z != pass.offsetZ)) && (s_offTask != state->displayListCounter))
            {
                s_offTask = state->displayListCounter;
                std::fprintf(stderr, "[static-terrain] record offset %d,%d differs from the anchor's %d,%d task %llu\n", s_mv_off_x, s_mv_off_z, pass.offsetX, pass.offsetZ,
                    (unsigned long long)state->displayListCounter);
            }

            static int32_t s_lastOx = INT32_MIN;
            static int32_t s_lastOz = INT32_MIN;

            if (s_check && ((ox != s_lastOx) || (oz != s_lastOz)))
            {
                std::fprintf(stderr, "[static-terrain] origin %d,%d offset %d,%d map shift %d,%d root %.1f,%.1f task %llu\n", ox, oz, pass.offsetX, pass.offsetZ,
                    ox * rs64lights::TerrainTileSpan - pass.offsetX, oz * rs64lights::TerrainTileSpan - pass.offsetZ, s_root_x, s_root_z, (unsigned long long)state->displayListCounter);
                s_lastOx = ox;
                s_lastOz = oz;
            }

            return true;
        }

        // A 40-byte terrain record goes to the whole-map pass, the per-cell validation path, or the game's own terrain (f5_tile_quad / f5_tile_grid).
        // Which renderer runs and where each lives: RS64 docs/engine/rendering-and-ray-tracing.md#terrain-renderers.
        void op_05_record(State* state, DisplayList** dl)
        {

            const uint32_t w0 = (*dl)->w0;

            // ROGUESQ_LOG_GFX_TASK: an op-05 header whose byte 1 (samples per row) is not 5 is walked as a plain 8-byte command.
            static const bool s_lg = rs64env::on("ROGUESQ_LOG_GFX_TASK", false);
            static int s_n = 0;

            if (s_lg && ((w0 >> 16) & 0xFFu) != 0x05u && ++s_n <= 40) {
                std::fprintf(stderr, "[f5-op05] unusual header %08X %08X next %08X %08X\n", w0, (*dl)->w1, (*dl)[1].w0, (*dl)[1].w1);
                std::fflush(stderr);
            }

            if (((w0 >> 16) & 0xFFu) != 0x05u)
            {
                return;
            }

            ++s_task_tiles;

            // 05 05 02 = flat tile, 05 05 00 = heightfield grid.
            const bool flatTile = ((w0 >> 8) & 0x2u) != 0;

            if (!f5_terrain_pass_record(state, *dl, flatTile) && !f5_static_terrain_tile(state, *dl, flatTile))
            {
                if (flatTile) {
                    f5_tile_quad(state, *dl);
                }
                else {
                    f5_tile_grid(state, *dl);
                }
            }

            if (rs64lights::sceneCaptureEnabled(rs64lights::config()) && rs64lights::config().shadowTerrain)
            {
                f5_capture_terrain(state, true);
                f5_note_terrain_tile(state, *dl, flatTile);
            }

            (*dl) += 4;
        }

        // 0x03: 24 bytes: byte 1 selects a DMEM slot, the next 16 bytes are stored there inline.
        // 0x80 = viewport (vscale x,y,z,pad, vtrans x,y,z,pad in 2-bit fixed).
        // 0x82 = texcoord scale at DMEM 0x140: 4 hi halfwords (s,t,s,t) then 4 lo halfwords, 16.16.
        // The tri path multiplies each raw per-face UV by it (vmudn lo / vmadh hi) to get S10.5;
        // the game sends (W-1)/128 per material, so raw UVs are 4.12 normalized, not 8.8 texels.
        // Texture and UV fixes, and when the fault is the game's instead: RS64 docs/engine/rendering-and-ray-tracing.md#textures-and-animated-textures.
        static thread_local int32_t s_tc_scale[2] = { 0, 0 };
        // Fog = two signed 16.16 words: M at DMEM 0x160 (moveword 8 or 03 88) and O at DMEM 0x164
        // (moveword 0x0A or 03 88). The ucode stores alpha = 255 * clamp(depth*M + O, 0, 1). RT64 takes
        // alpha = depth*mul + offset, so mul = 255*M, offset = 255*O, written as floats: the values
        // exceed RT64's int16 setFog range (a ramp only ~0.001 of depth wide).
        static double s_f5_fog_m = 0.0, s_f5_fog_o = 0.0;
        // Fog as the game would set it at stock range (f5_cloud_floor_fog).
        static bool s_f5_fog_stock = false;
        static void f5_apply_fog(State* state) {
            static int s_nofog = -1;
            if (s_nofog < 0) { s_nofog = rs64env::on("ROGUESQ_F5_NO_FOG") ? 1 : 0; }
            if (s_nofog) { state->rsp->fog.mul = 0.0f; state->rsp->fog.offset = 0.0f; state->rsp->fogChanged = true; return; }
            double m = s_f5_fog_m;
            double o = s_f5_fog_o;
            const double k = s_f5_fog_stock ? (double)rs64_fog_dist() : 1.0;
            const auto& p = state->rsp->projMatrixStack[state->rsp->projectionMatrixStackSize - 1];

            // The game scales its fog start and end by k; depth = A + B / z, so the stock fog at z is the scaled fog at k * z.
            if ((k > 1.0) && ((double)p[3][3] == 0.0) && ((double)p[2][3] != 0.0)) {
                const double a = (double)p[2][2] / (double)p[2][3];
                o += a * m * (1.0 - 1.0 / k);
                m /= k;
            }

            state->rsp->fog.mul = (float)(255.0 * m);
            state->rsp->fog.offset = (float)(255.0 * o);
            state->rsp->fog.tailEnd = rs64_fog_tail_end();
            state->rsp->fog.radial = (rs64_vr_active() != 0) ? 1.0f : 0.0f;
            state->rsp->fogChanged = true;
            state->updateDrawStatusAttribute(DrawAttribute::FogColor);
        }

        // Battle Above Taloraan has no ground: its cloud floor (drawn under the camera's own matrix, ring slot 0, baked around the camera) and its
        // translucent cloud sheets (unlit, unculled: geometry mode 0x800005) swing round at the horizon as the craft banks once a longer draw distance
        // pushes the far plane and fog out. They keep the stock reach: the floor the stock fog, both the stock far plane (depth A + k(1 - A), the scaled
        // far plane being at depth 1). Everything else keeps the longer reach.
        static constexpr uint32_t kTaloraanLevel = 10u;
        static constexpr uint32_t kTaloraanCloudSheetGeom = 0x800005u;
        static void f5_cloud_floor(State* state, uint32_t mvOff) {
            const bool taloraan = (rd_be_u32(state->RDRAM, 0x80130B70u) == kTaloraanLevel);
            const double k = (taloraan || rs64_level_has_clouds()) ? (double)rs64_draw_dist() : 1.0;
            const auto& p = state->rsp->projMatrixStack[state->rsp->projectionMatrixStackSize - 1];
            float stockFar = 1.0f;
            if ((k > 1.0) && ((double)p[3][3] == 0.0) && ((double)p[2][3] != 0.0)) {
                const double a = (double)p[2][2] / (double)p[2][3];
                stockFar = (float)(a + k * (1.0 - a));
            }

            state->rsp->farClipGeomMode = (stockFar != 1.0f) ? kTaloraanCloudSheetGeom : 0u;
            state->rsp->farClipGeomDepth = stockFar;

            const int buf = f5_ring_buffer(mvOff);
            const bool floor = taloraan && ((buf == 0) || (buf == 1)) && (f5_ring_slot(mvOff) == 0);
            state->rsp->farClipDepth = floor ? stockFar : 1.0f;
            if (floor != s_f5_fog_stock) {
                s_f5_fog_stock = floor;
                f5_apply_fog(state);
            }
        }
        static void f5_set_viewport(State* state, const int16_t* vs, const int16_t* vt);
        void op_03_f5(State* state, DisplayList** dl) {
            const uint32_t sub = ((*dl)->w0 >> 16) & 0xFF;
            if (sub == 0x80) {
                const uint32_t a = (*dl)[1].w0, b = (*dl)[1].w1, c = (*dl)[2].w0, d = (*dl)[2].w1;
                const int16_t vs[4] = { (int16_t)(a >> 16), (int16_t)a, (int16_t)(b >> 16), (int16_t)b };
                const int16_t vt[4] = { (int16_t)(c >> 16), (int16_t)c, (int16_t)(d >> 16), (int16_t)d };
                f5_set_viewport(state, vs, vt);
            } else if (sub == 0x88) {
                s_f5_fog_m = (double)(int32_t)(*dl)[1].w0 / 65536.0;
                s_f5_fog_o = (double)(int32_t)(*dl)[1].w1 / 65536.0;
                f5_apply_fog(state);
            } else if (sub == 0x82) {
                const uint32_t hi = (*dl)[1].w0, lo = (*dl)[2].w0;
                s_tc_scale[0] = (int32_t)((hi & 0xFFFF0000u) | (lo >> 16));
                s_tc_scale[1] = (int32_t)((hi << 16) | (lo & 0xFFFFu));
            }
            (*dl) += 2;
        }

        // ------------------------------------------------ geometry state
        // Scratch RDRAM (zero on hardware in every golden): converted vertices + a viewport.

        static thread_local uint32_t s_cache_count = 0;
        static thread_local uint32_t s_vp_key = 0;

        // Factor 5's stream never sends G_MW_CLIP; stock ucode sets clip ratio 2 (guard band) in reset().
        // Without it the F5 path keeps the RSP default (1 = no guard band), so large/close geometry and
        // near terrain get clipped at the exact viewport edges. Match stock: apply ratio 2 (env-tunable).
        static void f5_apply_clip_ratio(State* state) {
            static int s_cr = -1;
            if (s_cr < 0) { s_cr = rs64env::integer("ROGUESQ_F5_CLIPRATIO", 2); if (s_cr < 1) s_cr = 1; if (s_cr > 15) s_cr = 15; }
            state->rsp->setClipRatioAll((int16_t)s_cr);
        }

        // Viewport from the stream's inline `03 80` block (2-bit fixed, N64 Vp layout).
        static void f5_set_viewport(State* state, const int16_t* vs, const int16_t* vt) {
            F5Vp* vp = reinterpret_cast<F5Vp*>(state->fromRDRAM(F5_VP_SCRATCH));
            // Factor 5's NDC is y-down (the ucode adds ndc*vscale with no negation; hw frame 300 puts the
            // X-wing at ndc y +0.8 = bottom of the screen). RT64 negates y for F3D, so hand it -vscale.y.
            vp->vscale[1] = vs[0]; vp->vscale[0] = (int16_t)-vs[1]; vp->vscale[3] = vs[2]; vp->vscale[2] = vs[3];
            vp->vtrans[1] = vt[0]; vp->vtrans[0] = vt[1]; vp->vtrans[3] = vt[2]; vp->vtrans[2] = vt[3];
            state->rsp->setViewport(0x80000000u | F5_VP_SCRATCH);
            f5_apply_clip_ratio(state);
            s_vp_key = 0xFFFFFFFFu;   // stream-provided: no synthesis until the next task
        }

        // Factor 5's stream never sends G_VIEWPORT (its ucode maps to the screen itself), so derive
        // one from the current scissor rectangle whenever it changes.
        static void f5_ensure_viewport(State* state) {
            const FixedRect& r = state->rdp->scissorRectStack[state->rdp->scissorStackSize - 1];
            int w = (r.lrx - r.ulx) / 4, h = (r.lry - r.uly) / 4;
            if (w <= 0 || w > 1024 || h <= 0 || h > 1024) { w = 320; h = 240; }
            const uint32_t key = ((uint32_t)w << 16) | (uint32_t)h;
            if (key == s_vp_key || s_vp_key == 0xFFFFFFFFu) return;
            s_vp_key = key;
            F5Vp* vp = reinterpret_cast<F5Vp*>(state->fromRDRAM(F5_VP_SCRATCH));
            const int16_t xs = (int16_t)(w * 2), ys = (int16_t)(h * 2);   // half-size in 2-bit fixed
            vp->vscale[1] = xs; vp->vscale[0] = (int16_t)-ys; vp->vscale[3] = 511; vp->vscale[2] = 0;
            vp->vtrans[1] = (int16_t)(xs + r.ulx / 2); vp->vtrans[0] = (int16_t)(ys + r.uly / 2); vp->vtrans[3] = 511; vp->vtrans[2] = 0;
            state->rsp->setViewport(0x80000000u | F5_VP_SCRATCH);
            f5_apply_clip_ratio(state);
        }

        // 0x01: matrix load. byte1 0x03 = projection, 0x02 = modelview; a matrix whose bottom-right
        // element is 0 with a non-zero [2][3] is a projection whatever the byte says.
        // ROGUESQ_F5_CULL_DIST=<units>: RT64-side per-object distance cull. op_01_matrix sets s_cull_skip
        // when a model's camera-space origin (modelview translation) exceeds the threshold; the geometry
        // emitters then drop its setVertex/drawIndexedTri, cutting render-thread draw-recording in dense
        // scenes. Layered on the game's own LOD, so keep the threshold far to avoid popping submitted
        // objects. Terrain (op_05, no 0x01) and effect billboards (op_bd) are unaffected. 0 disables.
        static bool s_cull_skip = false;
        static float f5_cull_dist2() {
            static float d2 = -1.0f;
            if (d2 < -0.5f) { const float d = rs64env::number("ROGUESQ_F5_CULL_DIST"); d2 = (d > 0.0f) ? d * d : 0.0f; }
            return d2;
        }

        // VR: the pause medal's camera-space depth (1 world unit) and the share of it it is moved to, in front of the player's craft.
        constexpr float kPauseMedalDepth = 256.0f;
        constexpr float kPauseMedalNear = 0.3f;
        constexpr float kPauseTextDepth = 0.95f * kPauseMedalNear * kPauseMedalDepth;

        void op_01_matrix(State* state, DisplayList** dl) {
            const uint32_t w0 = (*dl)->w0, w1 = (*dl)->w1;
            const uint32_t addr = state->rsp->fromSegmentedMasked(w1);
            if (addr + 64 > F5_CHUNK_RAM_END) return;
            // Ucode (IMEM 0x1484): byte1 bit0 selects projection (DMEM 0x590) vs modelview (0x5D0).
            const uint8_t* ram = state->RDRAM;
            const bool proj = ((w0 >> 16) & 1u) != 0;
            if (!f5_native_active()) return;
            f5_ensure_viewport(state);

            // Meshes the game builds every frame (no prebuilt chunks, e.g. the r_pow pickup) are identified by their scene node at the modelview load.
            if (!proj && (rs64lights::emitterLookupEnabled(rs64lights::config()) || rs64mcp::drawWatchArmed())) {
                const uint32_t node = f5_lookup_node_id(w1);
                const uint32_t item = (node >= 0x80000000u) ? rd_be_u32(ram, node + 0x10) : 0u;
                const uint32_t md = f5_vaddr_ok(item, 0x10) ? rd_be_u32(ram, item + 8) : 0u;
                F5MeshRegistry& reg = f5_mesh_registry(state);
                const auto mi = (md != 0) ? reg.md1Mesh.find(md) : reg.md1Mesh.end();
                if (mi != reg.md1Mesh.end()) {
                    s_pending_craft = (reg.craft[mi->second] != 0);
                    s_pending_nocast = f5_mesh_nocast(state, reg, mi->second);
                    s_pending_mesh = reg.names[mi->second];
                    s_pending_mesh_task = state->displayListCounter;
                    s_pending_mesh_src = "node";
                }
                else if (node >= 0x80000000u) {
                    // Another scene node's object starts here: drop a name left by a node that loaded its modelview but drew nothing (a collected
                    // r_pow pickup), or it lands on this object's vertices (the pickup light stuck to the player).
                    s_pending_craft = false;
                    s_pending_nocast = 0;
                    s_pending_mesh.clear();
                }
            }

            // Per-object distance cull: evaluate on the modelview load that delimits each object.
            {
                const float thr2 = f5_cull_dist2();
                if (thr2 > 0.0f && !proj) {
                    const float tx = (float)rd_be_s16(ram, addr + 2 * 12) + (float)rd_be_u16(ram, addr + 32 + 2 * 12) / 65536.0f;
                    const float ty = (float)rd_be_s16(ram, addr + 2 * 13) + (float)rd_be_u16(ram, addr + 32 + 2 * 13) / 65536.0f;
                    const float tz = (float)rd_be_s16(ram, addr + 2 * 14) + (float)rd_be_u16(ram, addr + 32 + 2 * 14) / 65536.0f;
                    s_cull_skip = (tx * tx + ty * ty + tz * tz) > thr2;
                    { static bool s_lg = rs64env::on("ROGUESQ_F5_CULL_LOG", false); static int s_n = 0;
                      if (s_lg && (++s_n & 31) == 0) { std::fprintf(stderr, "[f5-cull] dist=%.0f thr=%.0f skip=%d\n",
                          std::sqrt(tx*tx+ty*ty+tz*tz), std::sqrt(thr2), (int)s_cull_skip); std::fflush(stderr); } }
                } else {
                    s_cull_skip = false;
                }
            }

            // Stamp each per-object modelview with its stable scene-node id (populated by the game hook) so RT64 pairs
            // the same object across frames by id (ORDER_LINEAR) instead of by geometry.
            if (!proj) {
                  uint32_t id = 0;
                  if (f5_node_id_enabled()) {
                      const uint32_t nodePtr = f5_lookup_node_id(w1);   // raw node ptr, or 0
                      if (nodePtr >= 0x80000000u) {
                          id = 0x20000000u | (nodePtr & 0x00FFFFFFu) | (f5_node_regrid_generation(state->RDRAM, nodePtr) << 24);
                          if (s_cut_node == nodePtr) {
                              state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64Cut = true;
                              static const bool s_logCut = rs64env::on("ROGUESQ_F5_STATIC_TERRAIN_CHECK", false);
                              if (s_logCut) {
                                  std::fprintf(stderr, "[cut] id %08X task %llu\n", id, (unsigned long long)state->displayListCounter);
                              }

                              s_cut_node = 0;
                          }

                          if (s_rebase.node == nodePtr) {
                              auto& rebase = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64Rebase;
                              rebase.push_back({ id, s_rebase.x, s_rebase.z });
                              rebase.push_back({ f5_terrain_anchor_id(), s_rebase.x, s_rebase.z });
                              s_rebase_task = state->displayListCounter;
                              s_rebase.node = 0;
                          }
                      }
                  }
                  // Tow cable segments: an id by position from the ship end replaces the node id.
                  const uint32_t cableAlias = f5_lookup_node_alias(w1);
                  if (cableAlias != 0) {
                      id = cableAlias;
                  }
                  s_mv_candidate_id = id;
                  s_mv_last_w1 = w1;
                  { static const bool s_lg = rs64env::on("ROGUESQ_LOG_INTERP_PAIR", false);
                    if (s_lg && (id == 0)) {
                        static std::map<uint32_t, uint32_t> s_hist;
                        static uint64_t s_ht = ~0ull;
                        if (state->displayListCounter != s_ht) {
                            if (!s_hist.empty() && ((state->displayListCounter % 60) == 0)) {
                                std::string line = "[noid]";
                                char buf[48];
                                for (auto& kv : s_hist) { std::snprintf(buf, sizeof(buf), " %06X:%u", kv.first, kv.second); line += buf; }
                                std::fprintf(stderr, "%s\n", line.c_str());
                            }
                            s_hist.clear();
                            s_ht = state->displayListCounter;
                        }
                        const uint32_t off = w1 & 0x00FFFFFFu;
                        const bool inRing = f5_ring_buffer(off) >= 0;
                        const uint32_t raw = inRing ? s_node_map[f5_ring_buffer(off)][std::max(0, f5_ring_slot(off))] : 0u;
                        s_hist[inRing ? (0x700000u | (raw ? 1u : 0u)) : (off & 0xFFFF00u)]++;
                    } }
                  if ((id != 0) && f5_node_sprite_dense(state, id)) {
                      id = 0;
                  }
                  if (id != 0) {   // never 0 (IGNORE) or 0xFFFFFFFF (AUTO)
                      // Transform-only: tile vertex sets change per frame, so vertex interpolation flickers.
                      state->rsp->matrixId(id, /*push*/false, /*proj*/false, /*decompose*/true,
                          G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE,
                          G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, /*vpos*/G_EX_COMPONENT_SKIP,
                          /*vtc*/G_EX_COMPONENT_SKIP, /*tile*/G_EX_COMPONENT_AUTO, /*lookat*/G_EX_COMPONENT_AUTO,
                          /*order*/G_EX_ORDER_LINEAR, /*aspect*/G_EX_ASPECT_AUTO, /*editable*/G_EX_EDIT_NONE,
                          /*idIsAddress*/false, /*editGroup*/false);
                  }
                  // Without an id the load would inherit the previous object's group and pair with it; fall back to RT64's auto matcher.
                  auto& grp = state->rsp->extended.modelMatrixIdStack[state->rsp->extended.modelMatrixIdStackSize - 1];
                  if ((id == 0) && (grp.matrixId != G_EX_ID_AUTO)) {
                      grp = TransformGroup();
                      state->rsp->extended.modelMatrixIdStackChanged = true;
                  }
            }

            hlslpp::float4x4 farMv;
            if (!proj && f5_far_modelview(ram, addr, farMv)) {
                state->rsp->matrixCommon(farMv, w1, 0x02);
            }
            else {
                state->rsp->matrix(w1, proj ? 0x03 : 0x02);   // F3D constants: PROJECTION=1, LOAD=2
            }

            // VR: the pause screen (the medal 1 world unit ahead and its labels) is drawn over the mission, so the player's craft nearer than it showed in
            // front in depth yet hidden by it. Scaled toward the eye it covers the same view and sits in front of the craft. A paused mission task draws it
            // after a depth clear, from its fourth framebuffer pair on; its texrect text follows in f5_vr_hud_quad.
            if (!proj && (g_active_overlay == 0) && (rs64_vr_session() != 0) && (rs64_game_paused() != 0)) {
                hlslpp::float4x4 &mv = state->rsp->modelMatrixStack[state->rsp->modelMatrixStackSize - 1];
                const auto &workload = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor];

                // The medal keeps its shape; any other model on the pause screen moves along its view ray onto the text plane, keeping its place and size on screen.
                const float tz = (float)mv[3][2];
                const bool medal = ((float)mv[3][0] == 0.0f) && ((float)mv[3][1] == 0.0f) && (tz == kPauseMedalDepth);

                if ((workload.currentFramebufferPairIndex() >= 3) && (tz > 0.0f)) {
                    const float scale = medal ? kPauseMedalNear : (kPauseTextDepth / tz);

                    for (int r = 0; r < 4; r++) {
                        mv[r].xyz = mv[r].xyz * scale;
                    }

                    state->rsp->modelViewProjChanged = true;
                }
            }

            // The sky dome (the first modelview of the frame's matrix ring) is drawn point sampled; its small cloud and haze textures stretched over the
            // dome showed as blocks and a hard band under 3-point filtering, so it always filters bilinearly. F5 sets no extended flags of its own.
            if (!proj) {
                const uint32_t off = w1 & 0x00FFFFFFu;
                const int ring = f5_ring_buffer(off);
                const bool skyDome = ((ring == 0) || (ring == 1)) && ((off & 0xFFFFu) == 0x40u);
                state->rdp->forceTrueBilerp(skyDome ? G_EX_BILERP_ALL : G_EX_BILERP_NONE);

                if (skyDome) {
                    const hlslpp::float4x4 &mv = state->rsp->modelMatrixStack[state->rsp->modelMatrixStackSize - 1];
                    const float cx = std::sqrt(float(mv[0][0] * mv[0][0] + mv[1][0] * mv[1][0] + mv[2][0] * mv[2][0]));
                    const float cz = std::sqrt(float(mv[0][2] * mv[0][2] + mv[1][2] * mv[1][2] + mv[2][2] * mv[2][2]));
                    const float zoom = (cz > 0.0f) ? (cx / cz) : 1.0f;

                    if ((zoom > 0.25f) && (zoom < 4.0f)) {
                        state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64CamZoom = zoom;
                    }
                }
            }

            if (!proj) {
                f5_regrid_after_load(state);
                f5_cloud_floor(state, w1 & 0x00FFFFFFu);
            }

            // ROGUESQ_LOG_FACE_UV: compose the full fixed-point matrix (int part + frac/65536)
            // and print its top-left 3x3 + translation. A ~90-deg rotation in the upper-left
            // 2x2 next to a rotated glyph face pins the defect on the transform, not the UVs.
            if (face_uv_log_enabled()) {
                static uint64_t s_mtask = ~0ull; static int s_m = 0;
                if (state->displayListCounter != s_mtask) { s_mtask = state->displayListCounter; s_m = 0; }
                if (++s_m <= 16) {
                    float M[16];
                    for (int i = 0; i < 16; ++i)
                        M[i] = (float)rd_be_s16(ram, addr + 2 * i) + (float)rd_be_u16(ram, addr + 32 + 2 * i) / 65536.0f;
                    std::fprintf(stderr,
                        "[face-mtx #%d] %s addr=%06X r0[% .3f % .3f % .3f] r1[% .3f % .3f % .3f] r2[% .3f % .3f % .3f] tr[% .1f % .1f % .1f]\n",
                        s_m, proj ? "PROJ" : "MDLV", w1 & 0x00FFFFFFu,
                        M[0], M[1], M[2], M[4], M[5], M[6], M[8], M[9], M[10], M[12], M[13], M[14]);
                    std::fflush(stderr);
                }
            }
            // F5 frame interpolation is RT64's built-in AUTO geometric matcher (enable via ROGUESQ_RT_INTERP
            // -> UserConfiguration.refreshRate). Explicit per-object matrixId stamping was tried extensively
            // (entity-ptr, submit-order queue, mtx_ptr map, address-derived) and all mis-pair -> geometry
            // warp/flicker: F5 gives no stable deliverable per-object id. AUTO alone is best. See the plan.
        }

        // 0x02: per-vertex RGBA staging buffer for the next vertex batch.
        void op_02_colors(State*, DisplayList** dl) {
            s_last_op02_colorbuf = (*dl)->w1;
            s_last_op02_colorcnt = ((*dl)->w0 & 0xFFFu) + 1u;
        }

        // 0x04 / 0x14: vertex batch. Converts the 8-byte vertices + staged colors into N64 Vtx in
        // scratch RDRAM and loads them into RT64's cache at slot 0.
        void op_04_vertex(State* state, DisplayList** dl) {
            const uint32_t w0 = (*dl)->w0, w1 = (*dl)->w1;
            const uint32_t n = (w0 >> 10) & 0x3F;
            const uint32_t src = state->rsp->fromSegmentedMasked(w1);
            if (n == 0 || src + n * 8 > F5_CHUNK_RAM_END) return;
            if (!f5_native_active()) return;
            f5_ensure_viewport(state);
            const uint8_t* ram = state->RDRAM;
            const uint32_t cbuf = s_last_op02_colorbuf;
            const bool haveColors = cbuf >= 0x80000000u && ((cbuf & 0x00FFFFFFu) + n * 4) <= F5_CHUNK_RAM_END;
            RSP::Vertex* out = reinterpret_cast<RSP::Vertex*>(state->fromRDRAM(F5_VTX_SCRATCH));
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t va = w1 + i * 8;
                out[i].x = (int16_t)std::clamp<int32_t>(rd_be_s16(ram, va) + s_mv_off_x, -32768, 32767);
                out[i].y = (int16_t)rd_be_s16(ram, va + 2);
                out[i].z = (int16_t)std::clamp<int32_t>(rd_be_s16(ram, va + 4) + s_mv_off_z, -32768, 32767);
                out[i].flag = 0;
                out[i].s = 0;
                out[i].t = 0;
                const uint32_t c = haveColors ? rd_be_u32(ram, cbuf + i * 4) : 0xFFFFFFFFu;
                out[i].color.r = (uint8_t)(c >> 24);
                out[i].color.g = (uint8_t)(c >> 16);
                out[i].color.b = (uint8_t)(c >> 8);
                out[i].color.a = (uint8_t)c;
            }
            f5_mesh_vertex_dump(state, out, n);
            if (!s_cull_skip) {
                state->rsp->setVertex(0x80000000u | F5_VTX_SCRATCH, n, 0);
                if (s_pending_mesh_task == state->displayListCounter) {
                    f5_report_drawn(state, s_pending_mesh.empty() ? s_pending_mesh : (s_pending_mesh + " (" + s_pending_mesh_src + ")"), 0, n);
                }
                if (!s_pending_mesh.empty() && (s_pending_mesh_task == state->displayListCounter) && rs64lights::config().enabled) {
                    f5_push_mesh_presets(state, s_pending_mesh);
                }
                if (s_pending_craft && rs64lights::sceneCaptureEnabled(rs64lights::config())) {
                    auto& craft = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64Craft;
                    if (craft.empty() || (craft.back() != state->rsp->curTransformIndex)) {
                        craft.push_back(state->rsp->curTransformIndex);
                    }
                }
                // Laser bolts (pure light) and light-source glow cards never cast; a torpedo body does.
                if (s_pending_nocast == 4) {
                    state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64HdrGlow.push_back(state->rsp->curTransformIndex);
                }
                else if ((s_pending_nocast != 0) && rs64lights::sceneCaptureEnabled(rs64lights::config())) {
                    Workload &wl = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor];
                    auto &marked = (s_pending_nocast == 1) ? wl.rs64NoCast : ((s_pending_nocast == 3) ? wl.rs64EmissiveXlu : wl.rs64NoCastCutout);
                    marked.push_back(state->rsp->curTransformIndex);
                }
            }
            s_pending_nocast = 0;
            s_pending_craft = false;
            s_pending_mesh.clear();
            s_cache_count = n;
        }

        // ROGUESQ_F5_FLIPBOOK_BLEND (default on): tags the next draw with the effect's id so its animation image crossfades from the previous one. The new call needs its own tile entries.
        static void f5_flipbook_mark(State* state, uint32_t id) {
            static const bool s_on = rs64env::on("ROGUESQ_F5_FLIPBOOK_BLEND", true);

            if (!s_on || (state->drawCall.rs64FlipbookId == id)) {
                return;
            }

            state->flush();
            state->drawCall.rs64FlipbookId = id;
            state->updateDrawStatusAttribute(DrawAttribute::Texture);
        }

        // 0xBD: ucode LOAD OVERLAY 0x2C = camera-facing BILLBOARD sprite -> texrect (see project memory
        // animated-effect-sprites-invisible). Hardware projects the cached center vertex and emits a
        // screen-space texrect. First-pass HLE: emit a quad around the cached center (op_04) with the
        // record color + bound texture, GPU-projected. Gated ROGUESQ_F5_SPRITES (off until validated).
        void op_bd_sprite(State* state, DisplayList** dl) {
            static bool s_on = rs64env::on("ROGUESQ_F5_SPRITES", true);   // F5 billboard sprites (fire/smoke/explosion); ROGUESQ_F5_SPRITES=0 disables
            const uint32_t w0 = (*dl)->w0, w1 = (*dl)->w1;
            if (s_on && f5_native_active()) {
                const uint32_t slot = ((w0 >> 5) & 0x7F8u) / 0x28u;
                if (slot < s_cache_count && slot < F5_FACE_SLOT) {
                    const RSP::Vertex* cache = reinterpret_cast<const RSP::Vertex*>(state->fromRDRAM(F5_VTX_SCRATCH));
                    const RSP::Vertex c = cache[slot];
                    // 24-byte record (overlay 0x2C): w2 = fog color, w3 = half-extent (x hi, y lo),
                    // w4 = texture extent (S hi, T lo, 10.5). w0 bit0 swaps the axes (texrect-flip),
                    // bit1 / bit2 reverse S / T. The ucode's texrect starts S/T 0x10 (half a texel) early.
                    const uint32_t w3 = (*dl)[1].w1, w4 = (*dl)[2].w0;
                    const bool swap = (w0 & 1u) != 0;
                    int16_t halfX = (int16_t)(w3 >> 16), halfY = (int16_t)(w3 & 0xFFFFu);
                    if (swap) std::swap(halfX, halfY);
                    if (halfX <= 0 || halfX > 4000) halfX = 40;
                    if (halfY <= 0 || halfY > 4000) halfY = 40;
                    const float texS = (float)(int16_t)(w4 >> 16), texT = (float)(int16_t)(w4 & 0xFFFFu), uvOff = 16.0f;
                    RSP::Vertex* tmp = reinterpret_cast<RSP::Vertex*>(state->fromRDRAM(F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)));
                    int16_t us[4], vt[4];
                    const float sgx[4] = { -1, 1, -1, 1 }, sgy[4] = { -1, -1, 1, 1 };
                    for (int k = 0; k < 4; ++k) {
                        const float ax = (sgx[k] + 1.0f) * 0.5f, ay = (sgy[k] + 1.0f) * 0.5f;
                        float sf = swap ? ay : ax, tf = swap ? ax : ay;
                        if (w0 & 2u) sf = 1.0f - sf;
                        if (w0 & 4u) tf = 1.0f - tf;
                        us[k] = (int16_t)(sf * texS - uvOff);
                        vt[k] = (int16_t)(tf * texT - uvOff);
                    }
                    // Camera-facing billboard. F5's view matrix is identity (camera is baked into the MVP),
                    // so derive the world directions that project to pure screen X/Y from the MVP rows:
                    //   screenRight_world = cross(clipY_coeffs, clipW_coeffs)
                    //   screenUp_world    = cross(clipW_coeffs, clipX_coeffs)
                    // rsp->modelViewProjMatrix is refreshed lazily in setVertex and may still hold the previous object's; compose it here.
                    const hlslpp::float4x4 mv = hlslpp::mul(state->rsp->modelMatrixStack[state->rsp->modelMatrixStackSize - 1], state->rsp->viewProjMatrixStack[state->rsp->projectionMatrixStackSize - 1]);
                    const float cX[3] = { (float)mv[0][0], (float)mv[1][0], (float)mv[2][0] };  // clip.x coeffs
                    const float cY[3] = { (float)mv[0][1], (float)mv[1][1], (float)mv[2][1] };  // clip.y coeffs
                    const float cW[3] = { (float)mv[0][3], (float)mv[1][3], (float)mv[2][3] };  // clip.w coeffs
                    auto cross = [](const float a[3], const float b[3], float o[3]) {
                        o[0] = a[1]*b[2] - a[2]*b[1]; o[1] = a[2]*b[0] - a[0]*b[2]; o[2] = a[0]*b[1] - a[1]*b[0];
                    };
                    auto norm = [](float v[3]) { float l = std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); if (l > 1e-6f) { v[0]/=l; v[1]/=l; v[2]/=l; } };
                    float R[3], U[3]; cross(cY, cW, R); cross(cW, cX, U); norm(R); norm(U);
                    float rx = R[0], ry = R[1], rz = R[2], ux = U[0], uy = U[1], uz = U[2];
                    const bool haveView = (rx*rx + ry*ry + rz*rz) > 0.01f && (ux*ux + uy*uy + uz*uz) > 0.01f;
                    // Each sprite gets its own transform (the node transform moved to the sprite centre, quad built around the origin) so interpolation can pair particles one by one.
                    static const bool s_sprite_xform = rs64env::on("ROGUESQ_F5_SPRITE_XFORM", true);
                    const float ox = s_sprite_xform ? 0.0f : (float)c.x, oy = s_sprite_xform ? 0.0f : (float)c.y, oz = s_sprite_xform ? 0.0f : (float)c.z;
                    // With a per-sprite transform, build the quad at a fixed reference size and put the sprite's size in the transform scale, so a growing puff interpolates its size instead of stepping at the game rate. ROGUESQ_F5_SPRITE_SCALE_XFORM=0 bakes the size into the verts.
                    static const bool s_scale_xform = rs64env::on("ROGUESQ_F5_SPRITE_SCALE_XFORM", true);
                    constexpr float SpriteRefSize = 256.0f;
                    const float spriteSize = (float)std::max(halfX, halfY);
                    const bool scaleXform = s_sprite_xform && s_scale_xform && haveView;
                    const float qx = scaleXform ? SpriteRefSize * (float)halfX / spriteSize : (float)halfX;
                    const float qy = scaleXform ? SpriteRefSize * (float)halfY / spriteSize : (float)halfY;
                    for (int k = 0; k < 4; ++k) {
                        tmp[k] = c;
                        const float dx = sgx[k] * qx, dy = sgy[k] * qy;
                        if (haveView) {
                            tmp[k].x = (int16_t)(ox + dx * rx + dy * ux);
                            tmp[k].y = (int16_t)(oy + dx * ry + dy * uy);
                            tmp[k].z = (int16_t)(oz + dx * rz + dy * uz);
                        } else {
                            tmp[k].x = (int16_t)(ox + dx);
                            tmp[k].y = (int16_t)(oy + dy);
                            tmp[k].z = (int16_t)oz;
                        }
                        tmp[k].s = us[k]; tmp[k].t = vt[k];
                        tmp[k].color.r = tmp[k].color.g = tmp[k].color.b = tmp[k].color.a = 0xFF;  // white; PRIM carries the color
                    }
                    // Save the RDP state this sprite overrides so it does not leak into the FOLLOWING
                    // mesh/effect faces. op_bd only restored geometryMode; a leaked zSource=PRIM + primDepth
                    // (and prim color) collapses the next f5_emit_face quads to the sprite's single depth ->
                    // explosion-mesh sort artifacts.
                    const uint32_t savedOMH = state->rdp->otherMode.H, savedOML = state->rdp->otherMode.L;
                    const auto savedPrimD = state->rdp->primDepthStack[state->rdp->primDepthStackSize - 1];
                    const auto savedPrimC = state->rdp->primColorStack[state->rdp->primColorStackSize - 1];
                    // Game combine FC11A7FF = color TEXEL0*PRIM, alpha TEXEL1*PRIM_a: TEXEL0 is the light
                    // RGBA16 puff, TEXEL1 the I8 shape mask, PRIM = record w1 the per-sprite tint + fade.
                    state->rdp->setPrimColor(0, 0xFF, w1);
                    // The ucode sets the fog register per sprite (w2 RGB, alpha = the centre's fog) and leaves it set; the glint faces drawn after it blend fog by FOG
                    // alpha (otherL C410...), so without this they take the level's fog colour at full alpha. ROGUESQ_F5_SPRITE_FOGCOLOR=0 disables for A/B.
                    static const bool s_spriteFog = rs64env::on("ROGUESQ_F5_SPRITE_FOGCOLOR", true);
                    if (s_spriteFog && (state->rsp->geometryModeStack[state->rsp->geometryModeStackSize - 1] & G_FOG)) {
                        const float cz = (float)c.x * (float)mv[0][2] + (float)c.y * (float)mv[1][2] + (float)c.z * (float)mv[2][2] + (float)mv[3][2];
                        const float cw = (float)c.x * (float)mv[0][3] + (float)c.y * (float)mv[1][3] + (float)c.z * (float)mv[2][3] + (float)mv[3][3];
                        const float fog = (cw > 0.0f) ? ((std::max(cz, 0.0f) / cw) * state->rsp->fog.mul + state->rsp->fog.offset) : 255.0f;
                        const uint32_t fogA = (uint32_t)(255.0f * rs64lights::fogCurve(fog / 255.0f, state->rsp->fog.tailEnd));
                        state->rdp->setFogColor(((*dl)[1].w0 & 0xFFFFFF00u) | fogA);
                    }
                    // The game blender runs a FOG cycle first (otherL C4104A54); its color tracks the
                    // scene and washes the sprite. Use the plain non-fog 2-cycle alpha-over the explosion
                    // geometry uses so the sprite keeps its own color. Z_CMP on / Z_UPD off (0x10 set,
                    // 0x20 clear) + zSource=PRIM (0x04 set): depth-test the sprite without writing depth.
                    // The whole quad rasterizes at primDepth (RT64 RasterVS), so set primDepth to the
                    // center's own projected NDC depth below -- otherwise the sprite inherits a STALE
                    // primDepth from the last DL command (near on the first cinematic pass, far after the
                    // attract demo runs) which is the loop-dependent "behind terrain" bug.
                    // The quad is screen-parallel, so per-vertex depth equals primDepth on real frames and, unlike primDepth, follows frame interpolation (a constant primDepth sinks glows into the surfaces they sit on). ROGUESQ_F5_SPRITE_PIXEL_Z=0 restores zSource=PRIM.
                    static const bool s_pixelz = rs64env::on("ROGUESQ_F5_SPRITE_PIXEL_Z", true);
                    state->rdp->setOtherMode(state->rdp->otherMode.H, s_pixelz ? 0x00504A50u : 0x00504A54u);
                    // Billboards are UNLIT (hw draws them as screen-space texrects). Force lighting off
                    // so the scene's environment light doesn't modulate the sprite (white-scene -> white,
                    // dark-scene -> black). Restore the mode after.
                    uint32_t& gm = state->rsp->geometryModeStack[state->rsp->geometryModeStackSize - 1];
                    const uint32_t savedGM = gm;
                    gm &= ~(uint32_t)G_LIGHTING;
                    // Sprites on a node that drew at most 2 sprites last frame (laser bolts) get an id from the node and their order; particle-system sprites auto-pair by proximity.
                    // With ROGUESQ_F5_SPRITE_XFORM=0, sprites without a node id draw on a non-interpolated transform instead (they would otherwise pair with unrelated particles).
                    const auto& curGroup = state->rsp->extended.modelMatrixIdStack[state->rsp->extended.modelMatrixIdStackSize - 1];
                    const bool nodeHasId = (curGroup.matrixId != G_EX_ID_AUTO) && (curGroup.matrixId != G_EX_ID_IGNORE);
                    f5_sprite_count_rotate(state);
                    uint32_t ordinal = 0;
                    bool sparseNode = false;
                    if (s_mv_candidate_id != 0) {
                        ordinal = s_sprites_cur[s_mv_candidate_id]++;
                        auto prevIt = s_sprites_prev.find(s_mv_candidate_id);
                        sparseNode = (prevIt == s_sprites_prev.end()) || (prevIt->second <= 2);
                    }
                    const bool isolate = !s_sprite_xform && !nodeHasId;
                    auto& modelTop = state->rsp->modelMatrixStack[state->rsp->modelMatrixStackSize - 1];
                    const hlslpp::float4x4 savedModel = modelTop;
                    uint32_t flipId = 0;
                    if (s_sprite_xform) {
                        const uint32_t dlPhys = (uint32_t)(reinterpret_cast<const uint8_t*>(*dl) - state->RDRAM);
                        const uint32_t face = f5_lookup_sprite_face(dlPhys);
                        uint32_t spriteId = f5_face_sprite_id(state, face, s_mv_candidate_id, state->rdp->texture.address & 0xFFFFFFu, (float)c.x, (float)c.y, (float)c.z, (float)std::max(halfX, halfY));
                        if (spriteId != 0) {
                            // Identified by the emitting mesh face.
                        }
                        else if (nodeHasId && sparseNode) {
                            spriteId = 0x40000000u | ((s_mv_candidate_id * 0x9E3779B1u + ordinal * 0x85EBCA6Bu) & 0x0FFFFFFFu);
                        }
                        else {
                            spriteId = f5_world_sprite_id(state, savedModel, s_mv_candidate_id, ordinal, (float)c.x, (float)c.y, (float)c.z, (float)std::max(halfX, halfY));
                        }
                        if (spriteId != 0) {
                            flipId = spriteId;
                            state->rsp->matrixId(spriteId, /*push*/true, /*proj*/false, /*decompose*/true,
                                G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE,
                                G_EX_COMPONENT_SKIP, G_EX_COMPONENT_SKIP, G_EX_COMPONENT_AUTO, G_EX_COMPONENT_AUTO,
                                G_EX_ORDER_LINEAR, G_EX_ASPECT_AUTO, G_EX_EDIT_NONE, /*idIsAddress*/false, /*editGroup*/false);
                        }
                        else {
                            auto& ext = state->rsp->extended;
                            if (size_t(ext.modelMatrixIdStackSize) < ext.modelMatrixIdStack.size()) {
                                ext.modelMatrixIdStack[ext.modelMatrixIdStackSize++] = TransformGroup();
                            }
                            ext.modelMatrixIdStackChanged = true;
                        }
                        const hlslpp::float4x4 toCentre(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, (float)c.x, (float)c.y, (float)c.z, 1);
                        modelTop = hlslpp::mul(toCentre, savedModel);
                        if (scaleXform) {
                            const float s = spriteSize / SpriteRefSize;
                            const hlslpp::float4x4 scale(s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, 0, 0, 0, 1);
                            modelTop = hlslpp::mul(scale, modelTop);
                        }
                        state->rsp->modelViewProjChanged = true;
                    }
                    else if (isolate) {
                        state->rsp->matrixId(G_EX_ID_IGNORE, /*push*/true, /*proj*/false, /*decompose*/false,
                            G_EX_COMPONENT_SKIP, G_EX_COMPONENT_SKIP, G_EX_COMPONENT_SKIP, G_EX_COMPONENT_SKIP, G_EX_COMPONENT_SKIP,
                            G_EX_COMPONENT_SKIP, G_EX_COMPONENT_SKIP, G_EX_COMPONENT_SKIP, G_EX_COMPONENT_SKIP,
                            G_EX_ORDER_LINEAR, G_EX_ASPECT_AUTO, G_EX_EDIT_NONE, /*idIsAddress*/false, /*editGroup*/false);
                        state->rsp->modelViewProjChanged = true;
                    }
                    // VR turns a per-sprite transform (centred on the sprite) toward the head at render time.
                    state->rsp->rs64Billboard = s_sprite_xform && haveView;
                    state->rsp->setVertex(0x80000000u | (F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)), 4, F5_FACE_SLOT);
                    state->rsp->rs64Billboard = false;
                    // primDepth must equal the depth a normally-projected vertex gets here. RasterVS never
                    // applies an MVP: it rebuilds clip space from the CPU's posScreen (z_clip = posScreen.z*w),
                    // and for zSource=PRIM it uses z_clip = primDepth*w. So take the depth from the verts we
                    // just transformed. Re-multiplying the center through rsp->modelViewProjMatrix (the old
                    // code) reads a STALE matrix -- it is only refreshed lazily inside setVertex -- and stamped
                    // sprites ~2x too far (RenderDoc: w=8023 quad at ndc.z 0.9996 vs true 0.9979), so lasers
                    // and particles failed the depth test against water/structures ("trails cut through").
                    {
                        const int wc = state->ext.workloadQueue->writeCursor;
                        const auto &ps = state->ext.workloadQueue->workloads[wc].drawData.posScreen;
                        float z = 0.0f;
                        for (int k = 0; k < 4; ++k) z += (float)ps[state->rsp->indices[F5_FACE_SLOT + k]][2];
                        z *= 0.25f;
                        z = z < 0.0f ? 0.0f : (z > 1.0f ? 1.0f : z);
                        state->rdp->setPrimDepth((uint16_t)(z * 32767.0f), 0);
                    }
                    f5_count_auto(state, 2);
                    {
                        const int rb = f5_ring_buffer(s_mv_last_w1 & 0x00FFFFFFu);
                        f5_hud_probe_slot(state, (rb < 0) ? "sprite-fixedmtx" : (rb > 1) ? "sprite-ring2" : "sprite-ring0", F5_FACE_SLOT, 4);
                    }
                    f5_flipbook_mark(state, flipId);
                    state->rsp->drawIndexedTri(F5_FACE_SLOT, F5_FACE_SLOT + 3, F5_FACE_SLOT + 2);
                    state->rsp->drawIndexedTri(F5_FACE_SLOT, F5_FACE_SLOT + 1, F5_FACE_SLOT + 3);
                    f5_flipbook_mark(state, 0);
                    if (rs64mcp::drawWatchArmed()) {
                        f5_report_drawn(state, f5_sprite_key(state), F5_FACE_SLOT, 4);
                    }
                    if (rs64lights::config().enabled) {
                        const float modelScale = std::sqrt((float)savedModel[0][0] * (float)savedModel[0][0] + (float)savedModel[0][1] * (float)savedModel[0][1] + (float)savedModel[0][2] * (float)savedModel[0][2]);
                        // Where the sprite's light sits; a light preset keyed by its texture replaces the automatic light.
                        rs64lights::Candidate at;
                        at.transformIndex = state->rsp->curTransformIndex;
                        if (!s_sprite_xform) {
                            at.local[0] = (float)c.x;
                            at.local[1] = (float)c.y;
                            at.local[2] = (float)c.z;
                        }
                        // Explosions draw every flipbook frame at white PRIM, so the light follows the frame's own brightness: it fades as the fireball burns out.
                        // The lights go in at full weight and f5_sprite_emission has fullSync scale them by the frame's brightness.
                        const size_t firstLight = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64Lights.size();
                        at.intensity = 1.0f;
                        const std::string spriteKey = f5_sprite_key(state);
                        const bool presetLit = f5_push_sprite_presets(state, spriteKey, w1, spriteSize * modelScale, at);
                        rs64lights::Candidate lc;
                        const bool autoLit = !presetLit && rs64lights::spriteLight(w1, spriteSize * modelScale, rs64lights::config().spriteRadius, rs64lights::config().spriteRadiusMax, lc);
                        if (s_sprite_xform && (presetLit || autoLit)) {
                            state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].rs64EmissiveSprites.push_back(at.transformIndex);
                        }

                        if (autoLit) {
                            lc.transformIndex = at.transformIndex;
                            std::copy(at.local, at.local + 3, lc.local);
                            lc.priority = rs64lights::PrioritySprite;
                            f5_push_light(state, lc);
                        }
                        else if (!presetLit && rs64lights::config().log) {
                            // Distinct rejected prim colours (with the render tile's format), counted and listed every 300 rejections.
                            static std::map<uint64_t, uint32_t> s_rej;
                            static uint32_t s_n = 0;
                            const LoadTile& t0 = state->rdp->tiles[0];
                            if (s_rej.size() < 256) {
                                ++s_rej[(uint64_t(w1) << 16) | (uint64_t(t0.fmt) << 8) | t0.siz];
                            }
                            if ((++s_n % 300) == 0) {
                                std::fprintf(stderr, "[rt-lights] rejected sprites (prim fmt/siz=count):");
                                for (const auto& kv : s_rej) {
                                    std::fprintf(stderr, " %08X %u/%u=%u", uint32_t(kv.first >> 16), uint32_t((kv.first >> 8) & 0xFF), uint32_t(kv.first & 0xFF), kv.second);
                                }
                                std::fprintf(stderr, "\n");
                                s_rej.clear();
                            }
                        }
                        f5_sprite_emission(state, firstLight);
                    }
                    if (s_sprite_xform) {
                        modelTop = savedModel;
                        state->rsp->popMatrixId(1, false);
                        state->rsp->modelViewProjChanged = true;
                    }
                    else if (isolate) {
                        state->rsp->popMatrixId(1, false);
                        state->rsp->modelViewProjChanged = true;
                    }
                    gm = savedGM;
                    state->rdp->setOtherMode(savedOMH, savedOML);
                    state->rdp->primDepthStack[state->rdp->primDepthStackSize - 1] = savedPrimD;
                    state->rdp->primColorStack[state->rdp->primColorStackSize - 1] = savedPrimC;
                    s_task_faces += 2;
                }
            }
            // 24-byte record: the ucode dispatcher consumes w0/w1 and overlay 0x2C another 0x10.
            (*dl) += 2;
        }

        static bool f5_texrect_quad(State* state, const DisplayList* dl, uint32_t id, const char* probe, float dx, float dy, bool stIsZero = false, float pushDepth = 0.0f, bool screenFrustum = false, bool sharedGrid = false);

        // VR crawl: the camera-space depth the starfield was pushed to; the planet backdrop sits there too. 0 until a crawl draws its stars.
        static float s_crawl_star_depth = 0.0f;

        // Pixels the next f5_texrect_quad grows its rect by (left, top, right, bottom); clamped tiles keep the texture's edge in place.
        static float s_texrect_grow[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        // VR: a HUD element's texrect becomes a camera-space quad at the radar's depth, so it stays with the ship and lines up with the 3D radar disc
        // (the HUD pass places the radar node 0.9 world units ahead; camera space is world units x 256). The id is the rect's corner, which a still HUD element keeps.
        bool f5_vr_hud_quad(State* state, const DisplayList* dl) {
            constexpr float kHudDepth = 0.9f * 256.0f;
            const uint32_t ulx = (dl[0].w1 >> 14) & 0x3FFu;
            const uint32_t uly = (dl[0].w1 >> 2) & 0x3FFu;
            const uint32_t id = 0x82000000u | (ulx << 10) | uly;

            // In the cockpit the dashboard is nearer than the HUD depth, so what is drawn over it (subtitles, the monitors' contents) comes in front of it.
            constexpr float kDashboardTop = 0.62f;
            constexpr float kVrDashboardMeters = 0.45f;
            const FixedRect &sc = state->rdp->scissorRectStack[state->rdp->scissorStackSize - 1];
            const float top = float(sc.uly) + kDashboardTop * float(sc.lry - sc.uly);
            // The pause medal's menu text goes just in front of it (op_01_matrix moves the medal), all rows alike, so the two don't part as the head turns.
            const bool paused = (rs64_game_paused() != 0);
            const bool overDashboard = !paused && (rs64_vr_cockpit_view() != 0) && (float(dl[0].w1 & 0xFFFu) >= top);
            const float hudDepth = paused ? kPauseTextDepth : kHudDepth;
            const float depth = overDashboard ? kVrDashboardMeters * rs64_vr_units_per_meter() : hudDepth;
            return f5_texrect_quad(state, dl, id, "vr-hud", 0.0f, 0.0f, false, depth);
        }

        // VR in missions: a full-height texrect (the demo's closing wipe) drawn flat lands on the same pixels in each eye, so its edge sat at a different
        // spot per eye. It becomes one quad at the HUD depth instead, each side on a screen edge grown two screens further so a turned head stays covered.
        bool f5_vr_wipe_quad(State* state, const DisplayList* dl) {
            constexpr float kHudDepth = 0.9f * 256.0f;
            const FixedRect &sc = state->rdp->scissorRectStack[state->rdp->scissorStackSize - 1];
            const int32_t ulx = int32_t((dl[0].w1 >> 12) & 0xFFFu);
            const int32_t lrx = int32_t((dl[0].w0 >> 12) & 0xFFFu);
            const float width = float(sc.lrx - sc.ulx) / 4.0f;
            const float height = float(sc.lry - sc.uly) / 4.0f;

            s_texrect_grow[0] = (ulx <= sc.ulx + 4) ? 2.0f * width : 0.0f;
            s_texrect_grow[1] = 2.0f * height;
            s_texrect_grow[2] = (lrx + 4 >= sc.lrx) ? 2.0f * width : 0.0f;
            s_texrect_grow[3] = 2.0f * height;

            const bool drawn = f5_texrect_quad(state, dl, 0x84000000u, "vr-wipe", 0.0f, 0.0f, false, kHudDepth);

            std::fill(std::begin(s_texrect_grow), std::end(s_texrect_grow), 0.0f);
            return drawn;
        }

        // VR outside missions: a texrect drawn before any 3D face of its task is a backdrop (the crawl's planet), placed at half the far plane; menu text,
        // pictures and cutscene subtitles drawn over the 3D scene sit a meter ahead. Both stay where the game camera faces instead of following the head.
        // A 2D screen with a small model on it (the memory pak icon, 46 faces) keeps all its texrects on one plane; text pulled a meter ahead would shift between eyes.
        void f5_note_backdrop_texrect(State* state) {
            if (s_task_faces == 0) {
                s_backdrop_task = state->displayListCounter;
            }
        }

        bool f5_vr_scene_quad(State* state, const DisplayList* dl) {
            static uint64_t s_screenTask = ~0ull;
            static float s_screenDepth = 0.0f;
            const bool onScreen = (s_screenTask == state->displayListCounter);
            const bool screen2D = (s_task_faces < kScreenFaces) && (g_f5_task_faces < kScreenFaces);

            // With a virtual screen the whole 2D screen is drawn as on desktop and shown flat, so its texrects stay texrects.
            if (s_screen_mode && (rs64_vr_session() != 0) && (rs64_vr_has_screen() != 0)) {
                return false;
            }

            const bool backdrop = (s_task_faces == 0) || onScreen || screen2D;

            if (!backdrop && (g_active_overlay != 1) && (g_active_overlay != 2)) {
                return false;
            }

            float depth = rs64_vr_units_per_meter();

            if (onScreen) {
                depth = s_screenDepth;
            }
            else if (backdrop) {
                const hlslpp::float4x4 proj = state->rsp->viewProjMatrixStack[state->rsp->projectionMatrixStackSize - 1];
                const float w = float(proj[2][3]);

                // NDC z = a + b / z; the far plane is where it reaches +-1. Without a usable projection the screen sits 3 m ahead.
                depth = 3.0f * rs64_vr_units_per_meter();

                if (std::fabs(w) >= 1e-6f) {
                    const float a = float(proj[2][2]) / w;
                    const float b = float(proj[3][2]) / w;
                    const float farPlane = std::max(std::fabs(b / (1.0f - a)), std::fabs(b / (-1.0f - a)));

                    if (std::isfinite(farPlane) && (farPlane > 0.0f)) {
                        depth = 0.5f * farPlane;
                    }
                }

                s_screenTask = state->displayListCounter;
                s_screenDepth = depth;
                s_backdrop_task = state->displayListCounter;
            }

            // The crawl's planet is drawn as texrects after the starfield; it sits at the starfield's depth, not a picture's.
            if ((rs64_crawl_playing() != 0) && (s_crawl_star_depth > 0.0f)) {
                depth = s_crawl_star_depth;
            }

            if (!std::isfinite(depth) || !(depth > 0.0f)) {
                return false;
            }

            // A task with no clear fill of its own relies on a full-screen backdrop, so the area it leaves when the head turns is cleared to black first, once per task.
            static uint64_t s_cleared_task = ~0ull;

            if (backdrop && (s_cleared_task != state->displayListCounter) && (g_vr_fill_task != state->displayListCounter)) {
                RDP &rdp = *state->rdp;
                const uint32_t savedH = rdp.otherMode.H;
                const uint32_t savedL = rdp.otherMode.L;
                const FixedRect &sc = rdp.scissorRectStack[rdp.scissorStackSize - 1];

                s_cleared_task = state->displayListCounter;
                rdp.pushFillColor();
                rdp.setFillColor(0);
                rdp.setOtherMode(savedH | (3u << 20), savedL);
                rdp.fillRect(sc.ulx, sc.uly, sc.lrx, sc.lry);
                rdp.setOtherMode(savedH, savedL);
                rdp.popFillColor();
            }

            // A rect drawn from last task's texture (its nth draw, a few pixels from where it was) keeps a texture id, so every tile of a drifting picture pairs.
            // Others (an explosion's flipbook frame) keep a whole-pixel position id, which a drifting tile lost while its neighbour kept it.
            struct SceneRect { uint32_t addr; uint32_t nth; float x; float y; };
            static std::vector<SceneRect> s_prev_rects;
            static std::vector<SceneRect> s_cur_rects;
            static uint64_t s_rects_task = ~0ull;

            if (s_rects_task != state->displayListCounter) {
                s_rects_task = state->displayListCounter;
                s_prev_rects.swap(s_cur_rects);
                s_cur_rects.clear();
            }

            const uint32_t addr = state->rdp->texture.address;
            const float x = ((dl[0].w1 >> 12) & 0xFFFu) / 4.0f;
            const float y = (dl[0].w1 & 0xFFFu) / 4.0f;
            uint32_t nth = 0;

            for (const SceneRect &r : s_cur_rects) {
                nth += (r.addr == addr) ? 1u : 0u;
            }

            s_cur_rects.push_back({ addr, nth, x, y });

            bool tracked = false;

            for (const SceneRect &r : s_prev_rects) {
                tracked = tracked || ((r.addr == addr) && (r.nth == nth) && (std::fabs(r.x - x) < 8.0f) && (std::fabs(r.y - y) < 8.0f));
            }

            const uint32_t ulx = (dl[0].w1 >> 14) & 0x3FFu;
            const uint32_t uly = (dl[0].w1 >> 2) & 0x3FFu;
            const uint32_t id = tracked ? (0x85000000u | (((addr >> 3) ^ (nth * 0x9E37u)) & 0xFFFFFFu)) : (0x83000000u | (ulx << 10) | uly);
            return f5_texrect_quad(state, dl, id, "vr-scene", 0.0f, 0.0f, false, depth, backdrop, true);
        }

        extern "C" int rs64_f5_screen2d(void) {
            return s_screen_mode ? 1 : 0;
        }

        // Crosshair rings are texrects, which RT64 never interpolates. A texrect that matches a ring element of the HUD struct draws instead as a camera-space quad on its own transform id. ROGUESQ_F5_XHAIR_QUAD=0 keeps the texrect.
        bool f5_crosshair_quad(State* state, const DisplayList* dl) {
            static const bool s_on = rs64env::on("ROGUESQ_F5_XHAIR_QUAD", true);
            if (!s_on || !f5_native_active() || (((state->rdp->otherMode.H >> 20) & 3u) != 0)) {
                return false;
            }
            const uint32_t w0 = dl[0].w0, w1 = dl[0].w1;
            const rs64xhair::Rect r{ ((w1 >> 12) & 0xFFFu) / 4.0f, (w1 & 0xFFFu) / 4.0f, ((w0 >> 12) & 0xFFFu) / 4.0f, (w0 & 0xFFFu) / 4.0f };
            const uint8_t tile = (uint8_t)((w1 >> 24) & 7u);
            const int16_t dsdx = (int16_t)(dl[1].w1 >> 16), dtdy = (int16_t)(dl[1].w1 & 0xFFFFu);
            const auto &t = state->rdp->tiles[tile];
            const rs64xhair::TexSize tex{ (uint32_t)((t.lrs - t.uls) >> 2) + 1u, (uint32_t)((t.lrt - t.ult) >> 2) + 1u };
            const rs64xhair::Rect clip{ 0.0f, 0.0f, (float)rd_be_u32(state->RDRAM, rs64xhair::kFrameSizeAddr), (float)rd_be_u32(state->RDRAM, rs64xhair::kFrameSizeAddr + 4) };
            rs64xhair::Element els[rs64xhair::kElementCount];
            for (int i = 0; i < rs64xhair::kElementCount; i++) {
                const uint32_t b = rs64xhair::kHudBase + rs64xhair::kElementOffsets[i];
                union { uint32_t u; float f; } x, y;
                x.u = rd_be_u32(state->RDRAM, b + rs64xhair::kPosOffset);
                y.u = rd_be_u32(state->RDRAM, b + rs64xhair::kPosOffset + 4);
                els[i] = { x.f, y.f, rd_be_u32(state->RDRAM, b + rs64xhair::kFlagsOffset) };
            }
            // The drawTextGlyphRect hook stores how far it moved a ring in S and T (10.2 pixels); a whole ring otherwise has both 0.
            const int16_t moveX = (int16_t)(dl[1].w0 >> 16), moveY = (int16_t)(dl[1].w0 & 0xFFFFu);
            const bool moved = (moveX != 0) || (moveY != 0);
            const int ring = moved ? rs64xhair::ringOfTile(els, tex) : rs64xhair::ringOf(els, r, tex, dsdx, dtdy, clip);
            if (ring < 0) {
                return false;
            }

            // VR: the rings sit out where shots go, closer in the cockpit, so they don't double while the eyes are on a target ahead.
            constexpr float kVrReticleMeters = 15.0f;
            constexpr float kVrCockpitReticleMeters = 5.0f;
            const bool vr = rs64_vr_active() != 0;
            const float meters = (rs64_vr_cockpit_view() != 0) ? kVrCockpitReticleMeters : kVrReticleMeters;
            const float vrPush = vr ? meters * rs64_vr_units_per_meter() : 0.0f;
            return f5_texrect_quad(state, dl, 0x80000000u | (uint32_t)ring, (ring == 2) ? "xhair-quad-bomb" : ring ? "xhair-quad-in" : "xhair-quad-out", moveX / 4.0f, moveY / 4.0f, moved, vrPush);
        }

        // A credits glyph's interpolation id: the previous task's glyph with the same texture and x (the text only scrolls vertically) nearest in y, within
        // 8 px; lines are further apart than that and the text moves ~1.5 px a frame. RT64's automatic ids ignore the texture and paired different letters.
        // The game places glyphs on a half-pixel grid, so a ~0.67 px scroll steps 1, 1, 0 px and interpolation replays that uneven speed. Each glyph
        // draws at its own smoothed y (`shown`): last frame's plus the average step of all glyphs, eased toward the game's y and kept within a pixel of it.
        struct F5Glyph { uint32_t key; float y; float shown; uint32_t id; };
        static std::vector<F5Glyph> s_glyph_prev, s_glyph_cur;
        static uint64_t s_glyph_task = ~0ull;
        static uint32_t s_glyph_next = 0;
        static float s_glyph_speed = 0.0f;

        static uint32_t f5_credits_glyph_id(State* state, uint32_t key, float y, float& shown) {
            if (state->displayListCounter != s_glyph_task) {
                s_glyph_task = state->displayListCounter;
                s_glyph_prev.swap(s_glyph_cur);
                s_glyph_cur.clear();
            }
            F5Glyph* best = nullptr;
            float bestDist = 8.0f;
            for (F5Glyph& g : s_glyph_prev) {
                const float dist = std::fabs(g.y - y);
                if ((g.key == key) && (g.id != 0) && (dist < bestDist)) {
                    best = &g;
                    bestDist = dist;
                }
            }
            uint32_t id = 0;
            shown = y;
            if (best != nullptr) {
                id = best->id;
                best->id = 0;
                s_glyph_speed += 0.02f * ((y - best->y) - s_glyph_speed);

                const float predicted = best->shown + s_glyph_speed;

                shown = std::clamp(predicted + 0.05f * (y - predicted), y - 1.0f, y + 1.0f);
            }
            else {
                s_glyph_next = (s_glyph_next + 1) & 0xFFFFFFu;
                id = 0x81000000u | s_glyph_next;
            }
            s_glyph_cur.push_back({ key, y, shown, id });
            return id;
        }

        // The credits scroll their glyphs as texrects, which RT64 never interpolates, so they moved at 30 fps. Drawn as quads on stable ids they
        // interpolate like the 3D scene. ROGUESQ_F5_CREDITS_QUAD=0 keeps the texrects.
        bool f5_credits_glyph_quad(State* state, const DisplayList* dl) {
            static const bool s_on = rs64env::on("ROGUESQ_F5_CREDITS_QUAD", true);
            const uint32_t cycle = (state->rdp->otherMode.H >> 20) & 3u;
            if (!s_on || !f5_native_active() || !rs64_credits_active() || (cycle > 1)) {
                return false;
            }
            if (state->rdp->tiles[(dl[0].w1 >> 24) & 7u].fmt != G_IM_FMT_I) {
                return false;
            }
            const uint32_t ulx = (dl[0].w1 >> 12) & 0xFFFu;
            const uint32_t key = ((state->rdp->texture.address & 0xFFFFFFu) * 31u) ^ ulx;
            const float y = (dl[0].w1 & 0xFFFu) / 4.0f;
            float shown = y;
            const uint32_t id = f5_credits_glyph_id(state, key, y, shown);

            return f5_texrect_quad(state, dl, id, "credits-glyph", 0.0f, shown - y);
        }

        // Draws the texrect at dl, moved by dx, dy pixels, as a camera-space quad on transform `id`; false leaves it to the texrect path. stIsZero: dl's S and T hold something else and the texture starts at 0.
        // pushDepth > 0 slides the quad along its view rays to that camera-space depth: the same screen spot flat, that distance in stereo.
        static bool f5_texrect_quad(State* state, const DisplayList* dl, uint32_t id, const char* probe, float dx, float dy, bool stIsZero, float pushDepth, bool screenFrustum, bool sharedGrid) {
            const uint32_t w0 = dl[0].w0, w1 = dl[0].w1;
            const rs64xhair::Rect r{ ((w1 >> 12) & 0xFFFu) / 4.0f + dx, (w1 & 0xFFFu) / 4.0f + dy, ((w0 >> 12) & 0xFFFu) / 4.0f + dx, (w0 & 0xFFFu) / 4.0f + dy };
            const uint8_t tile = (uint8_t)((w1 >> 24) & 7u);
            const int16_t uls = stIsZero ? (int16_t)0 : (int16_t)(dl[1].w0 >> 16), ult = stIsZero ? (int16_t)0 : (int16_t)(dl[1].w0 & 0xFFFFu);
            const int16_t dsdx = (int16_t)(dl[1].w1 >> 16), dtdy = (int16_t)(dl[1].w1 & 0xFFFFu);

            // Un-project the rect corners onto a plane of constant screen depth through the current projection and viewport.
            const hlslpp::float4x4 proj = state->rsp->viewProjMatrixStack[state->rsp->projectionMatrixStackSize - 1];
            const auto &vp = state->rsp->viewportStack[state->rsp->viewportStackSize - 1];
            const hlslpp::float4x4 inv = hlslpp::inverse(proj);
            constexpr float ScreenDepth = 0.1f;
            // A 2D screen keeps no projection of its own (it inherits the last 3D scene's, view included), so it gets a fixed virtual screen centred ahead: the frame's width spans kScreenTanX each side.
            constexpr float kScreenTanX = 0.55f;
            const float pixelAspect = std::max(state->viHistory.top().vi.pixelAspect(), 0.25f);
            const float screenTan = kScreenTanX / std::max(float(state->rdp->colorImage.width) * 0.5f, 1.0f);
            auto unproject = [&](float sx, float sy, float out[3]) {
                if (screenFrustum) {
                    out[0] = (sx - (float)vp.translate.x) * screenTan;
                    out[1] = (sy - (float)vp.translate.y) * screenTan / pixelAspect;
                    out[2] = 1.0f;
                    return true;
                }

                const float nx = (sx - (float)vp.translate.x) / (float)vp.scale.x;
                const float ny = -(sy - (float)vp.translate.y) / (float)vp.scale.y;
                const float nz = (ScreenDepth - (float)vp.translate.z) / (float)vp.scale.z;
                float p[4];
                hlslpp::store(hlslpp::mul(hlslpp::float4(nx, ny, nz, 1.0f), inv), p);
                if (std::fabs(p[3]) < 1e-12f) {
                    return false;
                }
                out[0] = p[0] / p[3];
                out[1] = p[1] / p[3];
                out[2] = p[2] / p[3];
                return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
            };
            const float* g = s_texrect_grow;
            const float sx[4] = { r.ulx - g[0], r.lrx + g[2], r.ulx - g[0], r.lrx + g[2] }, sy[4] = { r.uly - g[1], r.uly - g[1], r.lry + g[3], r.lry + g[3] };
            float corner[4][3], centre[3] = { 0.0f, 0.0f, 0.0f };
            for (int k = 0; k < 4; k++) {
                if (!unproject(sx[k], sy[k], corner[k])) {
                    return false;
                }
                for (int a = 0; a < 3; a++) {
                    centre[a] += 0.25f * corner[k][a];
                }
            }
            // sharedGrid (pictures on the VR screen plane): every rect takes the screen centre's depth push, so neighbours scale their shared edge alike.
            float screenCentre[3];
            if (sharedGrid && !unproject((float)vp.translate.x, (float)vp.translate.y, screenCentre)) {
                return false;
            }

            const float* depthRef = sharedGrid ? screenCentre : centre;

            // F5 projections carry no view, so the eye is the origin and scaling every point keeps it on its view ray. Only a perspective has rays.
            float push = 1.0f;
            if (pushDepth > 0.0f) {
                const bool perspective = screenFrustum || (std::fabs(float(proj[3][3])) < 1e-6f);
                if (!perspective || !(depthRef[2] > 0.0f)) {
                    return false;
                }

                // Never nearer than the unprojected depth, which sits just past the near plane.
                push = std::max(pushDepth / depthRef[2], 1.0f);
                for (int a = 0; a < 3; a++) {
                    centre[a] *= push;
                    for (int c = 0; c < 4; c++) {
                        corner[c][a] *= push;
                    }
                }
            }

            // Vertices are int16, so build the quad at a fixed size and carry the real size in the transform scale. 16384 keeps the rounding far below a pixel.
            constexpr float QuadRefSize = 16384.0f;
            float extent = 0.0f;
            for (int k = 0; k < 4; k++) {
                for (int a = 0; a < 3; a++) {
                    extent = std::max(extent, std::fabs(corner[k][a] - centre[a]));
                }
            }

            if (!(extent > 0.0f)) {
                return false;
            }

            const float scale = extent / QuadRefSize;

            // sharedGrid: a unit square the transform maps onto the corners, blended as a plain matrix, so corners that neighbouring tiles share move together.
            // With the shape in the vertices a resized tile drew its new shape at its blended centre, opening gaps between tiles in the in-between frames.
            float axisX[3];
            float axisY[3];
            float axisZ[3];

            for (int a = 0; a < 3; a++) {
                axisX[a] = (corner[1][a] - corner[0][a]) * 0.5f / QuadRefSize;
                axisY[a] = (corner[2][a] - corner[0][a]) * 0.5f / QuadRefSize;
            }

            axisZ[0] = axisX[1] * axisY[2] - axisX[2] * axisY[1];
            axisZ[1] = axisX[2] * axisY[0] - axisX[0] * axisY[2];
            axisZ[2] = axisX[0] * axisY[1] - axisX[1] * axisY[0];

            const float axisLen = std::sqrt(axisX[0] * axisX[0] + axisX[1] * axisX[1] + axisX[2] * axisX[2]);

            if (sharedGrid && !(axisLen > 0.0f)) {
                return false;
            }

            for (int a = 0; a < 3; a++) {
                axisZ[a] = sharedGrid ? (axisZ[a] / axisLen) : 0.0f;
            }

            RSP::Vertex* tmp = reinterpret_cast<RSP::Vertex*>(state->fromRDRAM(F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)));
            for (int k = 0; k < 4; k++) {
                RSP::Vertex v = {};
                const int16_t unitX = (k & 1) ? (int16_t)QuadRefSize : (int16_t)-QuadRefSize;
                const int16_t unitY = (k & 2) ? (int16_t)QuadRefSize : (int16_t)-QuadRefSize;
                v.x = sharedGrid ? unitX : (int16_t)std::lround((corner[k][0] - centre[0]) / scale);
                v.y = sharedGrid ? unitY : (int16_t)std::lround((corner[k][1] - centre[1]) / scale);
                v.z = sharedGrid ? (int16_t)0 : (int16_t)std::lround((corner[k][2] - centre[2]) / scale);
                v.s = (int16_t)(uls + (int32_t)std::lround((sx[k] - r.ulx) * dsdx / 32.0f));
                v.t = (int16_t)(ult + (int32_t)std::lround((sy[k] - r.uly) * dtdy / 32.0f));
                v.color.r = v.color.g = v.color.b = v.color.a = 0xFF;
                tmp[k] = v;
            }

            const auto savedTex = state->rsp->textureState;
            state->rsp->setTexture(tile, 0, 1, 0xFFFF, 0xFFFF);
            uint32_t &gm = state->rsp->geometryModeStack[state->rsp->geometryModeStackSize - 1];
            const uint32_t savedGM = gm;
            gm &= ~(uint32_t)(G_LIGHTING | G_FOG | G_TEXTURE_GEN | state->rsp->cullBothMask);
            state->rsp->matrixId(id, /*push*/true, /*proj*/false, /*decompose*/!sharedGrid,
                G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE,
                G_EX_COMPONENT_SKIP, G_EX_COMPONENT_SKIP, G_EX_COMPONENT_AUTO, G_EX_COMPONENT_AUTO,
                G_EX_ORDER_LINEAR, G_EX_ASPECT_AUTO, G_EX_EDIT_NONE, /*idIsAddress*/false, /*editGroup*/false);
            auto &modelTop = state->rsp->modelMatrixStack[state->rsp->modelMatrixStackSize - 1];
            const hlslpp::float4x4 savedModel = modelTop;
            modelTop = sharedGrid
                ? hlslpp::float4x4(axisX[0], axisX[1], axisX[2], 0, axisY[0], axisY[1], axisY[2], 0, axisZ[0], axisZ[1], axisZ[2], 0, centre[0], centre[1], centre[2], 1)
                : hlslpp::float4x4(scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, scale, 0, centre[0], centre[1], centre[2], 1);
            state->rsp->modelViewProjChanged = true;
            // The RDP samples a rect at pixel corners, a quad half a pixel further at their centres, so an unclamped tile blended in the texel past its edge
            // (TMEM beyond the tile): a seam along every edge of a tiled picture.
            LoadTile &tile0 = state->rdp->tiles[tile];
            LoadTile &tile1 = state->rdp->tiles[(tile + 1) & 7];
            const LoadTile savedTile0 = tile0;
            const LoadTile savedTile1 = tile1;

            if (sharedGrid) {
                tile0.cms |= G_TX_CLAMP;
                tile0.cmt |= G_TX_CLAMP;
                tile1.cms |= G_TX_CLAMP;
                tile1.cmt |= G_TX_CLAMP;
                state->updateDrawStatusAttribute(DrawAttribute::Texture);
            }

            state->rsp->setVertex(0x80000000u | (F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)), 4, F5_FACE_SLOT);
            f5_hud_probe_slot(state, probe, F5_FACE_SLOT, 4);
            state->rsp->drawIndexedTri(F5_FACE_SLOT, F5_FACE_SLOT + 2, F5_FACE_SLOT + 3);
            state->rsp->drawIndexedTri(F5_FACE_SLOT, F5_FACE_SLOT + 3, F5_FACE_SLOT + 1);

            if (sharedGrid) {
                tile0 = savedTile0;
                tile1 = savedTile1;
                state->updateDrawStatusAttribute(DrawAttribute::Texture);
            }

            modelTop = savedModel;
            state->rsp->popMatrixId(1, false);
            state->rsp->modelViewProjChanged = true;
            gm = savedGM;
            state->rsp->textureState = savedTex;
            return true;
        }

        // raw UV * 16.16 scale -> S10.5, as the ucode's vmudn/vmadh pair (result clamped to int16).
        static inline int16_t f5_tc_apply(int16_t raw, int32_t scale) {
            const int64_t v = ((int64_t)raw * (int64_t)scale) >> 16;
            return (int16_t)(v > 32767 ? 32767 : (v < -32768 ? -32768 : v));
        }

        // Pushes the interpolation group a tracked face draws under; the caller pops it after drawing.
        static void f5_push_face_id(State* state, uint32_t id) {
            state->rsp->matrixId(id, /*push*/true, /*proj*/false, /*decompose*/true,
                G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE, G_EX_COMPONENT_INTERPOLATE,
                G_EX_COMPONENT_AUTO, G_EX_COMPONENT_SKIP, G_EX_COMPONENT_AUTO, G_EX_COMPONENT_AUTO,
                G_EX_ORDER_LINEAR, G_EX_ASPECT_AUTO, G_EX_EDIT_NONE, /*idIsAddress*/false, /*editGroup*/false);
            state->rsp->modelViewProjChanged = true;
        }

        // VR: a camera-facing quad (glints, fire) faces the game camera, so a turned head saw it edge-on. It is centred on its own transform, which
        // the head-rotation pass turns toward the eye like a sprite.
        static void f5_vr_billboard(State* state, RSP::Vertex* tmp, int n, const hlslpp::float4x4& savedModel) {
            auto& modelTop = state->rsp->modelMatrixStack[state->rsp->modelMatrixStackSize - 1];
            float cx = 0.0f;
            float cy = 0.0f;
            float cz = 0.0f;
            for (int k = 0; k < n; ++k) {
                cx += tmp[k].x;
                cy += tmp[k].y;
                cz += tmp[k].z;
            }

            cx = std::round(cx / n);
            cy = std::round(cy / n);
            cz = std::round(cz / n);

            for (int k = 0; k < n; ++k) {
                tmp[k].x = (int16_t)(tmp[k].x - cx);
                tmp[k].y = (int16_t)(tmp[k].y - cy);
                tmp[k].z = (int16_t)(tmp[k].z - cz);
            }

            const hlslpp::float4x4 toCentre(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, cx, cy, cz, 1);
            modelTop = hlslpp::mul(toCentre, savedModel);
            state->rsp->modelViewProjChanged = true;
            state->rsp->rs64Billboard = true;
        }

        // VR crawl: the starfield sits only ~4x the logo's depth, a wall right behind the text in stereo. Scaling it about the eye keeps every star on
        // its view ray and moves the sheet back; the planet backdrop follows it (s_crawl_star_depth).
        static void f5_vr_crawl_stars(State* state, const hlslpp::float4x4& savedModel) {
            auto& modelTop = state->rsp->modelMatrixStack[state->rsp->modelMatrixStackSize - 1];
            constexpr float kStarPush = 2.0f;
            const hlslpp::float4x4 proj = state->rsp->viewProjMatrixStack[state->rsp->projectionMatrixStackSize - 1];
            const float w = float(proj[2][3]);
            const float depth = std::fabs(float(savedModel[3][2]));
            float push = kStarPush;
            if ((std::fabs(w) >= 1e-6f) && (depth > 0.0f)) {
                const float a = float(proj[2][2]) / w;
                const float b = float(proj[3][2]) / w;
                const float farPlane = std::max(std::fabs(b / (1.0f - a)), std::fabs(b / (-1.0f - a)));
                if (std::isfinite(farPlane)) {
                    push = std::clamp(0.5f * farPlane / depth, 1.0f, kStarPush);
                }
            }

            const hlslpp::float4x4 scale(push, 0, 0, 0, 0, push, 0, 0, 0, 0, push, 0, 0, 0, 0, 1);
            modelTop = hlslpp::mul(savedModel, scale);
            s_crawl_star_depth = depth * push;
            state->rsp->modelViewProjChanged = true;
        }

        // Full-screen overlay quads (the pause dim) are world quads sized to the 4:3 frustum; widescreen would leave the sides uncovered, so they grow in their own plane.
        static void f5_widen_overlay_quad(State* state, RSP::Vertex* tmp, int n) {
            const int wc = state->ext.workloadQueue->writeCursor;
            const auto &pt = state->ext.workloadQueue->workloads[wc].drawData.posTransformed;
            float x0 = 9, x1 = -9, y0 = 9, y1 = -9;
            bool front = true;
            for (int k = 0; k < n; ++k) {
                const auto &p = pt[state->rsp->indices[F5_FACE_SLOT + k]];
                const float w = (float)p[3];
                if (w <= 0.0f) {
                    front = false;
                    break;
                }
                const float x = (float)p[0] / w, y = (float)p[1] / w;
                x0 = std::min(x0, x);
                x1 = std::max(x1, x);
                y0 = std::min(y0, y);
                y1 = std::max(y1, y);
            }
            const bool fullScreen = front && (x0 <= -1.0f) && (x1 >= 1.0f) && (y0 <= -1.0f) && (y1 >= 1.0f) && (x1 < 2.0f) && (x0 > -2.0f) && (std::fabs(x0 + x1) < 0.2f) && (std::fabs(y0 + y1) < 0.2f);

            // VR draws no pause dim (untextured black prim at partial alpha): a plane can't cover a turning head, so its edges showed. It collapses to a point.
            const interop::ColorCombiner &cc = state->rdp->colorCombinerStack[state->rdp->colorCombinerStackSize - 1];
            const hlslpp::float4 &prim = state->rdp->primColorStack[state->rdp->primColorStackSize - 1];
            const bool pauseDim = ((cc.L & 0x00FFFFFFu) == 0x00FFFFFFu) && (cc.H == 0xFFFE7638u) && ((float)prim.x == 0.0f) && ((float)prim.y == 0.0f) && ((float)prim.z == 0.0f) &&
                ((float)prim.w > 0.0f) && ((float)prim.w < 1.0f);

            if (pauseDim && (rs64_vr_session() != 0) && (rs64_game_paused() != 0)) {
                for (int k = 1; k < n; ++k) {
                    tmp[k] = tmp[0];
                }

                state->rsp->setVertex(0x80000000u | (F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)), n, F5_FACE_SLOT);
                return;
            }

            if (fullScreen) {
                float cx = 0, cy = 0, cz = 0;
                for (int k = 0; k < n; ++k) {
                    cx += tmp[k].x;
                    cy += tmp[k].y;
                    cz += tmp[k].z;
                }
                cx /= n;
                cy /= n;
                cz /= n;
                auto grow = [](float c, int16_t v) { return (int16_t)std::clamp(c + (v - c) * 4.0f, -32768.0f, 32767.0f); };
                for (int k = 0; k < n; ++k) {
                    tmp[k].x = grow(cx, tmp[k].x);
                    tmp[k].y = grow(cy, tmp[k].y);
                    tmp[k].z = grow(cz, tmp[k].z);
                }
                state->rsp->setVertex(0x80000000u | (F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)), n, F5_FACE_SLOT);
            }
        }

        // Scene nodes of the static ground marks (explosion scorches) the game tested lately, filled by rs64_f5_note_ground_mark. They share the drop shadows'
        // material and fade with a translucent prim, but no ray-traced shadow stands in for them.
        static std::atomic<uint32_t> s_ground_marks[64] = {};
        static std::atomic<uint32_t> s_ground_mark_next{ 0 };

        void f5_note_ground_mark_impl(uint32_t node) {
            s_ground_marks[s_ground_mark_next.fetch_add(1, std::memory_order_relaxed) % std::size(s_ground_marks)].store(node, std::memory_order_relaxed);
        }

        static bool f5_is_ground_mark(uint32_t node) {
            if (node == 0) {
                return false;
            }

            for (const auto &mark : s_ground_marks) {
                if (mark.load(std::memory_order_relaxed) == node) {
                    return true;
                }
            }

            return false;
        }

        // Emit one face from cache indices. Texcoords are per-face, so the referenced vertices are
        // re-emitted into temp slots with their UVs scaled by the current 03 82 texcoord scale.
        static void f5_emit_face(State* state, const uint32_t* idx, int n, const uint32_t* st, uint32_t colorWord) {
            if (!f5_native_active()) return;

            // The game's drop shadows (a craft silhouette on an intensity texture, combiner FC1217FF FFFFFE38, black translucent prim colour) give way to
            // the ray-traced sun shadows when those are on. The opening crawl's text uses the same material with an opaque prim.
            const hlslpp::float4& prim = state->rdp->primColorStack[state->rdp->primColorStackSize - 1];
            const interop::ColorCombiner& cc = state->rdp->colorCombinerStack[state->rdp->colorCombinerStackSize - 1];
            const bool dropShadow = ((cc.L & 0x00FFFFFFu) == 0x001217FFu) && (cc.H == 0xFFFFFE38u) && (state->rdp->texture.fmt == G_IM_FMT_I) && ((float)prim.x == 0.0f) &&
                ((float)prim.y == 0.0f) && ((float)prim.z == 0.0f) && ((float)prim.w > 0.0f) && ((float)prim.w < 1.0f);
            if (rs64lights::config().shadows && dropShadow && !f5_is_ground_mark(f5_lookup_node_id(s_mv_last_w1))) {
                return;
            }

            RSP::Vertex* tmp = reinterpret_cast<RSP::Vertex*>(state->fromRDRAM(F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)));
            const uint32_t cbuf = s_last_op02_colorbuf;
            const bool haveColors = cbuf >= 0x80000000u && ((cbuf & 0x00FFFFFFu) + 0x100u) <= F5_CHUNK_RAM_END;
            // word 2 = per-vertex byte offsets into the op_02 color buffer (v0..v3 in bytes 1,2,3,0)
            const uint32_t cofs[4] = { (colorWord >> 16) & 0xFF, (colorWord >> 8) & 0xFF, colorWord & 0xFF, colorWord >> 24 };
            for (int k = 0; k < n; ++k) {
                if (idx[k] >= F5_FACE_SLOT || idx[k] >= s_cache_count) {
                    return;   // garbage / stale index
                }
                tmp[k] = state->rsp->vertices[idx[k]];
                if (haveColors) {
                    const uint32_t c = rd_be_u32(state->RDRAM, cbuf + cofs[k]);
                    tmp[k].color.r = (uint8_t)(c >> 24); tmp[k].color.g = (uint8_t)(c >> 16);
                    tmp[k].color.b = (uint8_t)(c >> 8);  tmp[k].color.a = (uint8_t)c;
                }
                if (st) {
                    const int16_t rs = (int16_t)(st[k] >> 16), rt = (int16_t)(st[k] & 0xFFFF);
                    tmp[k].s = f5_tc_apply(rs, s_tc_scale[0]);
                    tmp[k].t = f5_tc_apply(rt, s_tc_scale[1]);
                }
            }
            // ROGUESQ_LOG_FACE_UV: per textured face, the source texture + tile format + raw/decoded
            // UVs + object-space vertex positions. Group by tex= to tell the glyph strip from the
            // X-wing preview; compare UV order vs position order to catch a transposed-UV (rotation).
            if (st && face_uv_log_enabled()) {
                static uint64_t s_futask = ~0ull; static int s_fu = 0;
                if (state->displayListCounter != s_futask) { s_futask = state->displayListCounter; s_fu = 0; }
                if (++s_fu <= 24) {
                    const uint32_t texaddr = state->rdp->texture.address & 0x00FFFFFFu;
                    const LoadTile& T = state->rdp->tiles[0];
                    std::fprintf(stderr, "[face-uv #%d] n=%d tex=%06X fmt=%u siz=%u line=%u uls=%u lrs=%u |",
                        s_fu, n, texaddr, T.fmt, T.siz, T.line, T.uls, T.lrs);
                    for (int k = 0; k < n; ++k)
                        std::fprintf(stderr, " v%d raw=%08X s=%d t=%d pos=(%d,%d,%d)",
                            k, st[k], (int)tmp[k].s, (int)tmp[k].t, (int)tmp[k].x, (int)tmp[k].y, (int)tmp[k].z);
                    std::fprintf(stderr, "\n");
                    std::fflush(stderr);
                }
            }
            // Copy cycle type + triangles is undefined on hardware (RT64 asserts): a stale-walk symptom, skip the face.
            if (state->rdp->otherMode.cycleType() == G_CYC_COPY) { ++s_task_faces; return; }
            // DIAG (ROGUESQ_LOG_GBI): the filter/cycle a MODEL face actually draws with. Point vs bilerp
            // decides whether models are blocky (point) or smooth. Bounded to the first few faces.
            { static int s_ff = 0; if (gbi_log_enabled() && ++s_ff <= 8) {
                std::fprintf(stderr, "[f5-face] n=%d textFilt=%u cycle=%u otherH=0x%08X otherL=0x%08X\n",
                    n, state->rdp->otherMode.textFilt(), state->rdp->otherMode.cycleType(),
                    state->rdp->otherMode.H, state->rdp->otherMode.L);
                std::fflush(stderr); } }
            // Effect meshes (explosion debris/exhaust, tex 0x543xxx) set zSource=PRIM (otherL 0xC810xxxx)
            // without an 0xEE, so RT64 would rasterize them at a stale primDepth. Synthesize one from the
            // face's own projected depth. Skipped when the game sent its own 0xEE (the sky pins itself to
            // 0x7FBE; overriding that drew the horizon haze over far structures). ROGUESQ_F5_MESH_PRIMDEPTH=0 A/B.
            if (!s_cull_skip) {
                f5_probe_face_verts(state, tmp, n, (state->rdp->otherMode.L & 0x04u) != 0);
                bool bakedGroup = false;
                uint32_t flipId = 0;
                {
                    const uint32_t mvOff = s_mv_last_w1 & 0x00FFFFFFu;
                    const bool inRing = f5_ring_buffer(mvOff) >= 0;
                    const auto &curGrp = state->rsp->extended.modelMatrixIdStack[state->rsp->extended.modelMatrixIdStackSize - 1];
                    const uint32_t taggedFace = f5_take_mapped_face(s_face_cmd_dl);
                    if ((s_mv_candidate_id == 0) && !inRing && (s_mv_last_w1 != 0) && (curGrp.matrixId == G_EX_ID_AUTO)) {
                        // Faces the game tagged at emission carry their particle's identity; the rest are tracked by position.
                        uint32_t id = f5_oriented_face_id(state, taggedFace);
                        if (id == 0) {
                            id = f5_baked_face_id(state, tmp, n);
                        }

                        if (id != 0) {
                            f5_push_face_id(state, id);
                            bakedGroup = true;
                            flipId = ((id >> 28) == 0xAu) ? id : 0u;
                        }
                    }
                }
                auto& modelTop = state->rsp->modelMatrixStack[state->rsp->modelMatrixStackSize - 1];
                const hlslpp::float4x4 savedModel = modelTop;
                const bool billboard = (flipId != 0) && (n >= 3) && (rs64_vr_active() != 0);
                if (billboard) {
                    f5_vr_billboard(state, tmp, n, savedModel);
                }

                // VR crawl: the starfield is pushed back about the eye.
                const bool crawlStars = !billboard && (rs64_vr_active() != 0) && (rs64_crawl_playing() != 0) && (state->rdp->texture.fmt == G_IM_FMT_I) &&
                    ((cc.L & 0x00FFFFFFu) == 0x00127FFFu) && (cc.H == 0xFFFFFC3Fu);
                if (crawlStars) {
                    f5_vr_crawl_stars(state, savedModel);
                }

                // The crawl blends the stars toward black by their fog amount, and VR measures fog by distance, past the flat depth (pushed or not), so the
                // stars draw with no fog; the text keeps its fog. Fog stays on: without it the blend reads the vertex alpha and the stars go fully black.
                const interop::RSPFog savedFog = state->rsp->fog;
                if (crawlStars) {
                    state->rsp->fog.mul = 0.0f;
                    state->rsp->fog.offset = 0.0f;
                    state->rsp->fogChanged = true;
                }
                state->rsp->setVertex(0x80000000u | (F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)), n, F5_FACE_SLOT);
                state->rsp->rs64Billboard = false;
                static const bool s_widen_overlay = rs64env::on("ROGUESQ_F5_OVERLAY_WIDEN", true);
                if (s_widen_overlay && !billboard && (n == 4) && (st == nullptr)) {
                    f5_widen_overlay_quad(state, tmp, n);
                }
                float flatDepth = -1.0f;
                if ((state->rdp->otherMode.L & 0x04u) && !s_prim_depth_from_game) {
                    static const bool s_mpd = rs64env::on("ROGUESQ_F5_MESH_PRIMDEPTH", true);
                    if (s_mpd) {
                        // Depth from the verts just transformed (posScreen.z == the GPU depth), not a
                        // re-multiply through rsp->modelViewProjMatrix, which is stale here -- see op_bd.
                        const int wc = state->ext.workloadQueue->writeCursor;
                        const auto &ps = state->ext.workloadQueue->workloads[wc].drawData.posScreen;
                        float z = 0.0f;
                        for (int k = 0; k < n; ++k) z += (float)ps[state->rsp->indices[F5_FACE_SLOT + k]][2];
                        z /= (float)n;
                        z = z < 0.0f ? 0.0f : (z > 1.0f ? 1.0f : z);
                        state->rdp->setPrimDepth((uint16_t)(z * 32767.0f), 0);
                        flatDepth = z;
                    }
                }
                else if (state->rdp->otherMode.L & 0x04u) {
                    // Game-sent 0xEE depth; the sky pins (0x7FBE/0x7FBF) stay constant.
                    const float d = state->rdp->primDepthStack[state->rdp->primDepthStackSize - 1].x;
                    if (d < (float)0x7F00 / 32767.0f) flatDepth = d;
                }
                // A constant primDepth does not follow frame interpolation, so glows and light shafts sink into (or pop out of) the surfaces they sit on between real frames.
                // ROGUESQ_F5_PRIM_FLATTEN puts the verts on the primDepth plane instead and draws with per-vertex depth; =0 keeps zSource=PRIM.
                static const bool s_flatten = rs64env::on("ROGUESQ_F5_PRIM_FLATTEN", true);
                const uint32_t savedL = state->rdp->otherMode.L;
                bool flattened = false;
                bool flatGroup = false;
                if (s_flatten && !billboard && !crawlStars && (flatDepth >= 0.0f) && (n <= 8) && f5_flatten_to_depth(state, tmp, n, flatDepth)) {
                    // Flattened verts depend on this frame's camera, so between real frames they must blend too: each face gets its own id (node + PRIM face order) with vertex interpolation.
                    static const bool s_flat_vtx = rs64env::on("ROGUESQ_F5_PRIM_FLATTEN_VTX", true);
                    { static const bool s_lg = rs64env::on("ROGUESQ_LOG_INTERP_PAIR", false); static int s_nn = 0;
                      if (s_lg && (s_mv_candidate_id == 0) && ((++s_nn % 100) == 1)) {
                          const auto &grp = state->rsp->extended.modelMatrixIdStack[state->rsp->extended.modelMatrixIdStackSize - 1];
                          std::fprintf(stderr, "[flat-noid] lastMV=%08X grp=%08X stack=%d count=%d\n", s_mv_last_w1, grp.matrixId, state->rsp->extended.modelMatrixIdStackSize, s_nn); } }
                    if (s_flat_vtx && (s_mv_candidate_id != 0)) {
                        static std::unordered_map<uint32_t, uint32_t> s_flat_ord;
                        static uint64_t s_flat_task = ~0ull;
                        if (state->displayListCounter != s_flat_task) {
                            s_flat_task = state->displayListCounter;
                            s_flat_ord.clear();
                        }
                        const uint32_t ord = s_flat_ord[s_mv_candidate_id]++;
                        const uint32_t id = 0x70000000u | ((s_mv_candidate_id * 0x9E3779B1u + ord * 0x85EBCA6Bu) & 0x0FFFFFFFu);
                        f5_push_face_id(state, id);
                        flatGroup = true;
                    }
                    state->rsp->setVertex(0x80000000u | (F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)), n, F5_FACE_SLOT);
                    state->rdp->setOtherMode(state->rdp->otherMode.H, savedL & ~0x04u);
                    flattened = true;
                    { static const bool s_lg = rs64env::on("ROGUESQ_LOG_INTERP_PAIR", false); static int s_nf = 0;
                      if (s_lg && ((++s_nf % 200) == 1)) {
                          const auto &ps = state->ext.workloadQueue->workloads[state->ext.workloadQueue->writeCursor].drawData.posScreen;
                          float err = 0.0f;
                          for (int k = 0; k < n; ++k) err = std::max(err, std::fabs((float)ps[state->rsp->indices[F5_FACE_SLOT + k]][2] - flatDepth));
                          std::fprintf(stderr, "[flatten] n=%d depth=%.5f maxErr=%.6f game=%d count=%d\n", n, flatDepth, err, (int)s_prim_depth_from_game, s_nf); } }
                }
                else if (s_flatten && !billboard && !crawlStars && (flatDepth >= 0.0f) && (n <= 8)) {
                    // Flatten refused (vertex behind the camera, extreme scale): load the verts again anyway so the face's vertex count matches frames where it succeeded, or vertex interpolation drops for that frame and the face snaps.
                    state->rsp->setVertex(0x80000000u | (F5_VTX_SCRATCH + F5_FACE_SLOT * sizeof(RSP::Vertex)), n, F5_FACE_SLOT);
                    { static const bool s_lg = rs64env::on("ROGUESQ_LOG_INTERP_PAIR", false); static int s_nr = 0;
                      if (s_lg && ((++s_nr % 50) == 1)) std::fprintf(stderr, "[flatten-refused] n=%d depth=%.5f count=%d\n", n, flatDepth, s_nr); }
                }
                f5_count_auto(state, 3);
                if (f5_ring_buffer(s_mv_last_w1 & 0x00FFFFFFu) > 1 || f5_ring_buffer(s_mv_last_w1 & 0x00FFFFFFu) < 0) {
                    f5_hud_probe_slot(state, (f5_ring_buffer(s_mv_last_w1 & 0x00FFFFFFu) < 0) ? "face-fixedmtx" : "face-ring2", F5_FACE_SLOT, n);
                }
                // Menu backdrop JPEG tiles (64x32 RGBA16 at k*0x1000+0xA10) are drawn as triangles only by the screen-change wipe strip; the game leaves them unclamped and unmasked, so filtering past the last texel reads the next TMEM row. Clamp them.
                const uint8_t rtile = state->rsp->textureState.tile & 7;
                const LoadTile savedTile = state->rdp->tiles[rtile];
                const uint32_t texAddr = f5_unmoved_address(state->rdp->texture.address & 0x00FFFFFFu);
                const bool backdropTile = (st != nullptr) && ((texAddr & 0xFFFu) == 0xA10u) && (texAddr >= 0x620000u) && (texAddr < 0x720000u) &&
                    (savedTile.siz == G_IM_SIZ_16b) && ((((savedTile.lrs - savedTile.uls) >> 2) + 1) == 64) && ((((savedTile.lrt - savedTile.ult) >> 2) + 1) == 32);
                if (backdropTile) {
                    state->rdp->setTile(rtile, savedTile.fmt, savedTile.siz, savedTile.line, savedTile.tmem, savedTile.palette, savedTile.cmt | G_TX_CLAMP, savedTile.cms | G_TX_CLAMP, savedTile.maskt, savedTile.masks, savedTile.shiftt, savedTile.shifts);
                }
                f5_flipbook_mark(state, flipId);
                state->rsp->drawIndexedTri(F5_FACE_SLOT, F5_FACE_SLOT + 1, F5_FACE_SLOT + 2);
                if (n == 4) state->rsp->drawIndexedTri(F5_FACE_SLOT, F5_FACE_SLOT + 2, F5_FACE_SLOT + 3);
                f5_flipbook_mark(state, 0);
                if (backdropTile) {
                    state->rdp->setTile(rtile, savedTile.fmt, savedTile.siz, savedTile.line, savedTile.tmem, savedTile.palette, savedTile.cmt, savedTile.cms, savedTile.maskt, savedTile.masks, savedTile.shiftt, savedTile.shifts);
                }
                if (flattened) {
                    state->rdp->setOtherMode(state->rdp->otherMode.H, savedL);
                }
                if (flatGroup) {
                    state->rsp->popMatrixId(1, false);
                    state->rsp->modelViewProjChanged = true;
                }
                if (bakedGroup) {
                    state->rsp->popMatrixId(1, false);
                    state->rsp->modelViewProjChanged = true;
                }
                if (billboard || crawlStars) {
                    modelTop = savedModel;
                    state->rsp->modelViewProjChanged = true;
                }

                if (crawlStars) {
                    state->rsp->fog = savedFog;
                    state->rsp->fogChanged = true;
                }
            }
            ++s_task_faces;
        }

        // A face command: n vertex indices (x5) in w1 in the ucode's order, bytes 1, 2, 3 then byte 0 (tris (0,1,2) (0,2,3)), and word 2 the per-vertex
        // colour offsets. With w0 & 2 the command is 32 bytes with a UV per vertex in words 4..7 (a triangle's last word is padding), else 16 bytes.
        // An unconditional 32 would read the next command as UVs and run the walk away on untextured faces.
        static void f5_face_command(State* state, DisplayList** dl, int n) {
            s_face_cmd_dl = (uint32_t)(reinterpret_cast<const uint8_t*>(*dl) - state->RDRAM);
            const uint32_t w0 = (*dl)->w0;
            const uint32_t w1 = (*dl)->w1;
            const uint32_t idx[4] = { ((w1 >> 16) & 0xFF) / 5u, ((w1 >> 8) & 0xFF) / 5u, (w1 & 0xFF) / 5u, (w1 >> 24) / 5u };
            if (w0 & 0x2) {
                const uint32_t st[4] = { (*dl)[2].w0, (*dl)[2].w1, (*dl)[3].w0, (*dl)[3].w1 };
                f5_emit_face(state, idx, n, st, (*dl)[1].w0);
                (*dl) += 3;
            }
            else {
                f5_emit_face(state, idx, n, nullptr, (*dl)[1].w0);
                (*dl) += 1;
            }
        }

        // 0xBF: triangle.
        void op_bf_tri(State* state, DisplayList** dl) {
            g_op_bf_count = g_op_bf_count + 1;
            f5_face_command(state, dl, 3);
        }

        // 0xB4: oriented quad. Chunk-tail filler (byte ramps) means the walk left the list: return.
        void op_b4_quad(State* state, DisplayList** dl) {
            static bool s_guard = !rs64env::on("ROGUESQ_F5_NOFILLERGUARD", false);
            if (s_guard && (f5_is_byte_ramp((*dl)->w0) || f5_is_byte_ramp((*dl)->w1))) {
                ++g_f5_heur[2];
                *dl = state->popReturnAddress();
                return;
            }

            f5_face_command(state, dl, 4);
        }

        // 0x13: quad with the 0xBF framing.
        void op_13_quad(State* state, DisplayList** dl) {
            f5_face_command(state, dl, 4);
        }

        // 0xBB: G_TEXTURE. The stream sends scale 0 (`BB000001 00000000`), which collapses RT64's
        // texcoords to texel 0; the ucode ignores the scale, so force full scale.
        void texture_f5(State* state, DisplayList** dl) {
            const uint8_t tile = (*dl)->p0(8, 3), level = (*dl)->p0(11, 3), on = (*dl)->p0(0, 8);
            uint16_t sc = (*dl)->p1(16, 16), tc = (*dl)->p1(0, 16);
            if (sc == 0) sc = 0xFFFF;
            if (tc == 0) tc = 0xFFFF;
            state->rsp->setTexture(tile, level, on, sc, tc);
        }


        // ---------------------------------------------------------------- setup
        void setup(GBI* gbi) {
            GBI_F3DEX::setup(gbi);

            // Factor 5 geometry stream.
            gbi->map[0x01] = &op_01_matrix;
            gbi->map[0x02] = &op_02_colors;
            gbi->map[0x03] = &op_03_f5;
            gbi->map[0x04] = &op_04_vertex;
            gbi->map[0x14] = &op_consume16;    // 16-byte state command (not a vertex batch)
            gbi->map[rs64hud::kMarkerOpcode] = &op_60_hud_side;
            gbi->map[0x13] = &op_13_quad;
            gbi->map[0xBF] = &op_bf_tri;
            gbi->map[0xB4] = &op_b4_quad;
            gbi->map[0xBB] = &texture_f5;

            // Flow.
            gbi->map[0x06] = &op_06_strict_dl;
            gbi->map[0x80] = &op_80_header;
            gbi->map[0xB5] = &op_b5_next_chunk;
            gbi->map[0x07] = &op_07_branch;
            gbi->map[0x05] = &op_05_record;

            // Ucode dispatch-table aliases (DMEM 0xD6 table): low opcodes 0x08..0x12 run the
            // same handlers as 0xBF..0xB5 (0x0C = G_TEXTURE follows every 0x05 sprite record).
            gbi->map[0x08] = &op_bf_tri;
            gbi->map[0x09] = &op_consume16;      // BE
            gbi->map[0x0A] = +[](State* s, DisplayList** dl) { ++g_f5_heur[0]; op_consume16(s, dl); };   // BD
            // Moveword 8 / 0x0A write the fog M / O words (see f5_apply_fog). F3D reads 0x0A as a light
            // color, so both are intercepted.
            { static GBIFunction s_mw = gbi->map[0xBC];
              s_mw_orig = s_mw;
              gbi->map[0xBC] = +[](State* state, DisplayList** dl) {
                  const uint32_t idx = (*dl)->w0 & 0xFF;
                  if (idx == 8 || idx == 0x0A) {
                      const double v = (double)(int32_t)(*dl)->w1 / 65536.0;
                      if (idx == 8) s_f5_fog_m = v; else s_f5_fog_o = v;
                      f5_apply_fog(state);
                      return;
                  }
                  s_mw_orig(state, dl);
              }; }
            gbi->map[0x0B] = gbi->map[0xBC];     // moveword
            gbi->map[0x0C] = &texture_f5;        // BB
            gbi->map[0x0D] = gbi->map[0xBA];
            gbi->map[0x0E] = gbi->map[0xB9];
            gbi->map[0x0F] = gbi->map[0xB8];     // endDl
            gbi->map[0x10] = gbi->map[0xB7];
            gbi->map[0x11] = gbi->map[0xB6];
            gbi->map[0x12] = &op_b5_next_chunk;

            // Reused F3DEX bytes that carry Factor 5 data.
            gbi->map[0xB0] = &op_noop;   // F3DEX branch_z: packed data here
            gbi->map[0xB2] = &op_noop;   // F3DEX modify_vtx
            gbi->map[0xAF] = &op_noop;
            gbi->map[0xEF] = &op_noop;
            gbi->map[0xBD] = &op_bd_sprite;   // sprite emit (self-gated ROGUESQ_F5_SPRITES)
            gbi->map[0xBE] = &op_consume16;

            // RDP-state / raster wrappers (rt64_gbi_f5_rdpstate.cpp).
            // The Jade Moon shield dome (vertex colour at a prim alpha over a fog-shaded translucent mode) fades its base to black vertex colours that read as
            // see-through in the game, but the blend darkens what is behind them; adding the colour instead leaves black invisible.
            gbi->map[0xFC] = [](State *state, DisplayList **dl) {
                const uint32_t w0 = (*dl)->w0;
                const uint32_t w1 = (*dl)->w1;
                setCombine_logged(state, dl);

                constexpr uint32_t kShadeColorPrimAlphaW0 = 0xFCFFFFFFu;
                constexpr uint32_t kShadeColorPrimAlphaW1 = 0xFFFE7638u;
                constexpr uint32_t kFogXluL = 0xC8104A50u;
                constexpr uint32_t kBlendOneM = 0x00020000u;
                if ((w0 == kShadeColorPrimAlphaW0) && (w1 == kShadeColorPrimAlphaW1) && (state->rdp->otherMode.L == kFogXluL)) {
                    state->rdp->setOtherMode(state->rdp->otherMode.H, kFogXluL | kBlendOneM);
                }
            };
            gbi->map[0xF5] = &setTile_logged;
            gbi->map[0xF6] = &fillRect_logged;
            gbi->map[0xF7] = &GBI_RDP::setFillColor;
            gbi->map[0xB9] = [](State *state, DisplayList **dl) {
                setOtherModeL_logged(state, dl);
                if ((state->rdp->otherMode.L & 0x04u) == 0) s_prim_depth_from_game = false;
            };
            gbi->map[0xEE] = [](State *state, DisplayList **dl) {
                GBI_RDP::setPrimDepth(state, dl);
                s_prim_depth_from_game = true;
            };
            gbi->map[0xBA] = &setOtherModeH_logged;
            gbi->map[0xED] = &setScissor_logged;
            gbi->map[0xFD] = &setTextureImage_filtered;
            gbi->map[0xF0] = &loadTLUT_guarded;
            gbi->map[0xF3] = &loadBlock_guarded;
            gbi->map[0xF4] = &loadTile_guarded;
            gbi->map[0xFF] = &setColorImage_filtered;
            gbi->map[0xE4] = &texrectLLE_guarded;
            gbi->map[0xE5] = &texrectFlipLLE_guarded;

            // Chunk-bounded fetch around every handler (must be last).
            f5_install_bounded(gbi, std::make_integer_sequence<int, UCODE_MAP_SIZE>{});
        }
    }
}

// Called per object by a game-side hook on traverseSceneGraphRecursive's matrix-write site
// (before_vram 0x800155e4): ringDst = a0 (the matrix output cursor MEM_W[0x8011DC5C]),
// nodeId = the scene node pointer (register s2). Feeds op_01_matrix's ROGUESQ_F5_NODE_ID lookup.
// Safe no-op until that hook exists; the lookup falls back to G_EX_ID_AUTO when the map is empty.
extern "C" void rs64_f5_map_node(uint32_t ringDst, uint32_t nodeId) {
    RT64::GBI_F3DFACTOR5::f5_map_node_impl(ringDst, nodeId);
}

// Game-side hook in advanceNpcOnCurvedPath at a static ground mark's view test: node = the mark's scene node (mark + 0x20), kept out of the drop-shadow filter.
extern "C" void rs64_f5_note_ground_mark(uint32_t node) {
    RT64::GBI_F3DFACTOR5::f5_note_ground_mark_impl(node);
}

// Game-side hook in renderLitMeshFaceGroup at each 0xBD emission: dlAddr = the command's DL address, face = the emitting mesh face.
extern "C" void rs64_f5_map_sprite(uint32_t dlAddr, uint32_t face) {
    RT64::GBI_F3DFACTOR5::f5_map_sprite_impl(dlAddr, face);
}

// Every addNpcToVisibilityBucket call: a1 = submitted mesh instance, pool = the tow cable pool pointer (0x8010B6E0), state = the cable state word (0x8010B6E8). Cable segments arrive ship end first.
extern "C" void rs64_f5_cable_submit(uint32_t pool, uint32_t meshInstance, uint32_t state) {
    RT64::GBI_F3DFACTOR5::f5_cable_submit_impl(pool, meshInstance, state);
}
