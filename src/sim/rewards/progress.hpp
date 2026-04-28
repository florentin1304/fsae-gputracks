#pragma once

#include "sim.hpp"
#include "types.hpp"
#include "utils/centerline_arc.hpp"
#include "kinematics/bicycle_model.hpp"

namespace madsimple {

class Engine;

// Progress reward = velocity projected onto the track tangent * dt.
//
//   > 0  moving forward along the track  (positive learning signal)
//   < 0  moving backward                 (natural penalty, no cap)
//
// Sign comes from the velocity vector, not from index comparison, so it is
// correct on any track geometry.  Magnitude is in metres per step.
inline void progressRewardSystem(Engine &ctx,
                                  const Position &pos,
                                  const Velocity &vel,
                                  CenterlineProgressState &cl_state,
                                  ProgressReward &out)
{
    const Sim &sim       = ctx.data();
    const Centerline &cl = ctx.get<Centerline>(sim.mapEntity);

    if (cl.count < 2) {
        out.r = 0.f;
        return;
    }

    const int32_t curr = utils::closestCenterlineIndex(pos.x, pos.y, cl);
    cl_state.prev_closest_idx = curr;

    // Unit tangent in the forward (increasing-index) direction at curr.
    const int32_t next = (curr + 1) % cl.count;
    const float tx = cl.points[next].x - cl.points[curr].x;
    const float ty = cl.points[next].y - cl.points[curr].y;
    const float tlen = sqrtf(tx * tx + ty * ty);
    if (tlen < 1e-6f) {
        out.r = 0.f;
        return;
    }

    out.r = fmaxf(0.f, (vel.x * tx + vel.y * ty) / tlen
            * kinematics::kDefaultBicycleParams.dt);
}

}
