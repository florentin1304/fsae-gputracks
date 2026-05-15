#pragma once

#include "../types.hpp"

#include <cmath>
#include <cstdint>

namespace madsimple {
namespace utils {

inline float segmentLength2D(float ax, float ay, float bx, float by)
{
    float dx = bx - ax;
    float dy = by - ay;
    return sqrtf(dx * dx + dy * dy);
}

// Index of the centerline vertex nearest to (x, y). O(n). Returns -1 if empty.
inline int32_t closestCenterlineIndex(float x, float y, const Centerline &cl)
{
    if (cl.count < 1) {
        return -1;
    }
    int32_t best_i = 0;
    float best_d2 = 1e30f;
    for (int32_t i = 0; i < cl.count; ++i) {
        float dx = cl.points[i].x - x;
        float dy = cl.points[i].y - y;
        float d2 = dx * dx + dy * dy;
        if (d2 < best_d2) {
            best_d2 = d2;
            best_i  = i;
        }
    }
    return best_i;
}

/*
 * Arc length going FORWARD (increasing index, wrapping at N-1 → 0) from
 * vertex a to vertex b on a closed-loop centerline.
 *
 * The closing segment (last point back to first) is included when wrapping.
 * Returns 0 when a == b.
 */
inline float forwardArcClosed(const Centerline &cl, int32_t a, int32_t b)
{
    if (a == b) return 0.f;
    const int32_t N = cl.count;
    // Number of forward steps from a to b (always in [1, N-1]).
    const int32_t steps = (b - a + N) % N;
    float s = 0.f;
    for (int32_t t = 0; t < steps; ++t) {
        const int32_t k  = (a + t) % N;
        const int32_t k1 = (a + t + 1) % N;
        s += segmentLength2D(cl.points[k].x, cl.points[k].y,
                             cl.points[k1].x, cl.points[k1].y);
    }
    return s;
}

// Shortest arc length between vertices a and b on a closed-loop centerline
// (always positive). Picks whichever of the two paths around the loop is shorter.
inline float shortestArcClosed(const Centerline &cl, int32_t a, int32_t b)
{
    if (a == b) return 0.f;
    const int32_t N         = cl.count;
    const int32_t fwd_steps = (b - a + N) % N;
    const int32_t bwd_steps = N - fwd_steps;
    return fwd_steps <= bwd_steps
        ? forwardArcClosed(cl, a, b)
        : forwardArcClosed(cl, b, a);
}

/*
 * Signed arc length between vertices i and j on a CLOSED-LOOP centerline.
 *
 * Computes both the forward path (i→j, increasing index with wrap) and the
 * backward path (i→j, decreasing index with wrap = j→i forward), then picks
 * the shorter one:
 *   +fwd  when the shorter route goes forward (increasing index)
 *   -bwd  when the shorter route goes backward (decreasing index)
 *
 * This correctly handles the start/finish seam: one backward step from index 0
 * to index N-1 yields a small negative value, not +full_lap_length.
 */
// Total length of a closed centerline loop (sum of segment lengths).
inline float closedLoopLength(const Centerline &cl)
{
    if (cl.count < 2) return 0.f;
    float s = 0.f;
    for (int32_t i = 0; i < cl.count; ++i) {
        const int32_t j = (i + 1) % cl.count;
        s += segmentLength2D(cl.points[i].x, cl.points[i].y,
                             cl.points[j].x, cl.points[j].y);
    }
    return s;
}

// Vertex index at ~50% arc length forward from index 0 on a closed loop.
inline int32_t midpointCenterlineIndex(const Centerline &cl)
{
    if (cl.count < 1) return 0;
    if (cl.count < 2) return 0;

    const float lap_len = closedLoopLength(cl);
    if (lap_len < 1e-6f) return cl.count / 2;

    const float half = 0.5f * lap_len;
    float acc = 0.f;
    for (int32_t i = 0; i < cl.count; ++i) {
        const int32_t j = (i + 1) % cl.count;
        acc += segmentLength2D(cl.points[i].x, cl.points[i].y,
                               cl.points[j].x, cl.points[j].y);
        if (acc >= half) return j;
    }
    return cl.count / 2;
}

inline float signedClosedArcBetween(const Centerline &cl, int32_t i, int32_t j)
{
    if (cl.count < 2) return 0.f;
    if (i < 0) i = 0;
    if (j < 0) j = 0;
    if (i >= cl.count) i = cl.count - 1;
    if (j >= cl.count) j = cl.count - 1;
    if (i == j) return 0.f;

    const float fwd = forwardArcClosed(cl, i, j);
    const float bwd = forwardArcClosed(cl, j, i);
    return (fwd <= bwd) ? fwd : -bwd;
}

}  // namespace utils
}  // namespace madsimple
