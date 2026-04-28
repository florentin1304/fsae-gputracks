#pragma once

#include "../sim.hpp"
#include "../types.hpp"
#include "../utils/point_in_polygon.hpp"

#include <cmath>

namespace madsimple {

class Engine;

/*
 * Out-of-bounds from two nested track outlines
 *
 * cones_left and cones_right each form a closed polygon (last cone connects
 * back to the first). The intended layout is two similar outlines, one scaled
 * larger: the drivable strip is the *annulus* between them (outer minus inner).
 *
 * Steps:
 *  1) Compute each polygon's area (shoelace). The larger outline is treated
 *     as the *outer* boundary (it encloses the strip plus the region inside the
 *     smaller outline). The smaller outline is the *inner* boundary.
 *  2) Test the agent position with pointInPolygon2D for both polylines.
 *  3) In bounds (not OOB) iff the point is inside the outer polygon and
 *     outside the inner:  in_outer && !in_inner.
 *     That matches "in the corridor" for nested simple curves.
 *  4) If the two areas are nearly equal (degenerate / ambiguous which is
 *     outer), we cannot label outer vs inner reliably; we fall back to
 *     XOR(in_left, in_right), which matches the annulus rule when one polygon
 *     strictly contains the other but areas are indistinguishable in float.
 *
 * OutOfBounds.v = 0 when in bounds, 1 when out of bounds. Too few cones to
 * close a polygon → skip (v = 0).
 */
inline void outOfBoundsSystem(Engine &ctx,
                               const Position &pos,
                               OutOfBounds &out)
{
    const Sim &sim       = ctx.data();
    const LeftCones &lc  = ctx.get<LeftCones>(sim.mapEntity);
    const RightCones &rc = ctx.get<RightCones>(sim.mapEntity);

    if (lc.count < 3 || rc.count < 3) {
        out.v = 0;
        return;
    }

    const float area_l = utils::polygonAbsArea2D(lc.cones, lc.count);
    const float area_r = utils::polygonAbsArea2D(rc.cones, rc.count);

    const bool in_l =
        utils::pointInPolygon2D(pos.x, pos.y, lc.cones, lc.count);
    const bool in_r =
        utils::pointInPolygon2D(pos.x, pos.y, rc.cones, rc.count);

    const float eps =
        1e-4f * fmaxf(fmaxf(area_l, area_r), 1.f);
    bool in_corridor;
    if (fabsf(area_l - area_r) <= eps) {
        in_corridor = in_l != in_r;
    } else if (area_l > area_r) {
        in_corridor = in_l && !in_r;
    } else {
        in_corridor = in_r && !in_l;
    }

    out.v = in_corridor ? 0 : 1;
}

}
