#pragma once

#include "sim.hpp"
#include "types.hpp"
#include "utils/centerline_arc.hpp"

namespace madsimple {

class Engine;

// Progress reward = polyline arc length along the centerline between the
// previous step’s closest vertex and this step’s (see utils/centerline_arc.hpp).
inline void progressRewardSystem(Engine &ctx,
                                  const Position &pos,
                                  CenterlineProgressState &cl_state,
                                  ProgressReward &out)
{
    const Sim &sim        = ctx.data();
    const Centerline &cl  = ctx.get<Centerline>(sim.mapEntity);

    const int32_t curr =
        utils::closestCenterlineIndex(pos.x, pos.y, cl);

    if (curr < 0 || cl.count < 2) {
        out.r = 0.f;
        return;
    }

    if (cl_state.prev_closest_idx < 0) {
        cl_state.prev_closest_idx = curr;
        out.r                     = 0.f;
        return;
    }

    out.r = utils::signedPolylineArcBetween(cl, cl_state.prev_closest_idx,
                                            curr);
    cl_state.prev_closest_idx = curr;
}

}
