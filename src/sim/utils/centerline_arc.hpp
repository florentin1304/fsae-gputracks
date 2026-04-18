#pragma once

#include "types.hpp"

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
 * Signed arc length along the centerline polyline from vertex i to vertex j,
 * following consecutive segments only (no shortcut across chords, no wrapping).
 *
 * If j > i: sum of segment lengths from i→i+1→…→j (forward along the array).
 * If j < i: same magnitude along j→…→i but negative (backward along the array).
 * Same index → 0.
 *
 * This is the path length “through” every vertex between the two indices, as
 * requested — not the Euclidean distance between those two points in the plane.
 */
inline float signedPolylineArcBetween(const Centerline &cl, int32_t i,
                                      int32_t j)
{
    if (cl.count < 2) {
        return 0.f;
    }
    if (i < 0) {
        i = 0;
    }
    if (j < 0) {
        j = 0;
    }
    if (i >= cl.count) {
        i = cl.count - 1;
    }
    if (j >= cl.count) {
        j = cl.count - 1;
    }
    if (i == j) {
        return 0.f;
    }

    if (j > i) {
        float s = 0.f;
        for (int32_t k = i; k < j; ++k) {
            s += segmentLength2D(cl.points[k].x, cl.points[k].y,
                                 cl.points[k + 1].x, cl.points[k + 1].y);
        }
        return s;
    }

    float s = 0.f;
    for (int32_t k = j; k < i; ++k) {
        s += segmentLength2D(cl.points[k].x, cl.points[k].y,
                             cl.points[k + 1].x, cl.points[k + 1].y);
    }
    return -s;
}

}  // namespace utils
}  // namespace madsimple
