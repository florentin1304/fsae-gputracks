#pragma once

#include "../types.hpp"

#include <cmath>
#include <cstdint>

namespace madsimple {
namespace utils {

/*
 * polygonAbsArea2D — shoelace (surveyor’s) area
 *
 * Vertices are listed in order around the boundary; the polygon closes with an
 * implicit edge from poly[n-1] back to poly[0]. Walk the ring and accumulate
 *   sum_i (x_i * y_{i+1} - x_{i+1} * y_i).
 * The signed area is half that sum; we return fabs so winding direction does
 * not matter. Works for non-convex simple polygons (no self-intersection).
 * Used here only to compare two boundaries and pick which outline is “larger”.
 */
inline float polygonAbsArea2D(const Cone *poly, int32_t n)
{
    if (n < 3) {
        return 0.f;
    }
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        int32_t j = (i + 1) % n;
        s += (double)poly[i].x * (double)poly[j].y -
             (double)poly[j].x * (double)poly[i].y;
    }
    return (float)fabs(s * 0.5);
}

/*
 * pointInPolygon2D — ray casting / odd–even rule
 *
 * Cast a horizontal ray from (x,y) toward +x to infinity. For each polygon
 * edge, if the ray crosses that edge, toggle inside/outside. After all edges,
 * an odd number of crossings means the point lies in the polygon interior;
 * even means exterior (Jordan curve theorem for simple closed curves).
 *
 * For an edge from (xi,yi) to (xj,yj), we only consider intersections where
 * the ray’s y lies strictly between yi and yj (so horizontal edges are
 * skipped). The x-coordinate of the intersection with the horizontal line
 * through y is computed; if it lies to the right of (x,y), we count a
 * crossing. Non-convex polygons are fine; self-intersecting polylines are not.
 *
 * `poly` is an open ring; edge poly[n-1] → poly[0] closes the loop. n < 3 →
 * not a polygon, return false.
 */
inline bool pointInPolygon2D(float x, float y, const Cone *poly, int32_t n)
{
    if (n < 3) {
        return false;
    }

    bool inside = false;
    int32_t j   = n - 1;
    for (int32_t i = 0; i < n; ++i) {
        float yi = poly[i].y;
        float yj = poly[j].y;
        if ((yi > y) != (yj > y)) {
            float xi = poly[i].x;
            float xj = poly[j].x;
            float xinters = (xj - xi) * (y - yi) / (yj - yi) + xi;
            if (x < xinters) {
                inside = !inside;
            }
        }
        j = i;
    }
    return inside;
}

}  // namespace utils
}  // namespace madsimple
