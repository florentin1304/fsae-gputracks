#pragma once

#include "../sim.hpp"
#include "../types.hpp"
#include "../utils/centerline_arc.hpp"

#include <cmath>

namespace madsimple {

class Engine;

inline constexpr float kMetersPerSecondToKmh = 3.6f;

// Signed forward speed along the track tangent, in km/h.
//
//   > 0  moving forward along the track
//   < 0  moving backward
//
// Same heading convention as progressRewardSystem; magnitude is speed only
// (not multiplied by dt).
inline void velocityRewardSystem(Engine &ctx,
                                 const Position &pos,
                                 const Velocity &vel,
                                 VelocityReward &out)
{
    const Sim &sim       = ctx.data();
    const Centerline &cl = ctx.get<Centerline>(sim.mapEntity);

    if (cl.count < 2) {
        out.r = 0.f;
        return;
    }

    const int32_t curr = utils::closestCenterlineIndex(pos.x, pos.y, cl);
    const int32_t next = (curr + 1) % cl.count;
    const float tx = cl.points[next].x - cl.points[curr].x;
    const float ty = cl.points[next].y - cl.points[curr].y;
    const float tlen = sqrtf(tx * tx + ty * ty);
    if (tlen < 1e-6f) {
        out.r = 0.f;
        return;
    }

    const float forward_mps = (vel.x * tx + vel.y * ty) / tlen;
    out.r = forward_mps * kMetersPerSecondToKmh;
}

}
