#pragma once

#include "../types.hpp"
#include "../sim.hpp"
#include "../utils/circle_obbox.hpp"

#include <cmath>

namespace madsimple {

class Engine;

inline void coneCollisionPenaltySystem(Engine &ctx,
                                       const Position &pos,
                                       const Heading &heading,
                                       ConeCollisionPenalty &out)
{
    const Sim &sim = ctx.data();
    const LeftCones &lc = ctx.get<LeftCones>(sim.mapEntity);
    const RightCones &rc = ctx.get<RightCones>(sim.mapEntity);

    const float c = cosf(heading.angle);
    const float s = sinf(heading.angle);
    const float fwd_x = c;
    const float fwd_y = s;
    const float left_x = -s;
    const float left_y = c;

    const float box_cx = pos.x + sim.vehicleCenterOffset * fwd_x;
    const float box_cy = pos.y + sim.vehicleCenterOffset * fwd_y;

    auto hits_cone = [&](const Cone *cones, int32_t count) {
        for (int32_t i = 0; i < count; ++i) {
            if (utils::circleIntersectsOrientedBox(
                    box_cx, box_cy,
                    fwd_x, fwd_y, left_x, left_y,
                    sim.vehicleHalfLength, sim.vehicleHalfWidth,
                    cones[i].x, cones[i].y, sim.coneRadius)) {
                return true;
            }
        }
        return false;
    };

    out.r = (hits_cone(lc.cones, lc.count) || hits_cone(rc.cones, rc.count))
                ? -1.0f
                : 0.f;
}

}
