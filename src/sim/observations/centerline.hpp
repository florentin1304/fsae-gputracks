#pragma once

#include "../types.hpp"
#include "../sim.hpp"
#include "../utils/centerline_arc.hpp"

#include <cmath>

namespace madsimple {

// Fills CenterlineObservation with the next kObsCenterlinePoints vertices
// on the closed-loop centerline starting from the vertex closest to the agent.
// All points are expressed in the agent's ego frame:
//   forward  = component along heading  (+x in car frame)
//   lateral  = component 90° CCW (+y in car frame, positive = left of heading)
inline void centerlineObservationSystem(Engine &ctx,
                                         const Position &pos,
                                         const Heading &heading,
                                         const CenterlineProgressState &progress,
                                         CenterlineObservation &out)
{
    for (int32_t i = 0; i < kObsCenterlinePoints; ++i) {
        out.points[i][0] = 0.f;
        out.points[i][1] = 0.f;
    }

    const Sim &sim = ctx.data();
    const Centerline &cl = ctx.get<Centerline>(sim.mapEntity);

    if (cl.count < 1) {
        return;
    }

    // Use the stored closest index when available; fall back to a fresh search
    // at episode start (prev_closest_idx == -1).
    int32_t base_idx = progress.prev_closest_idx;
    if (base_idx < 0) {
        base_idx = utils::closestCenterlineIndex(pos.x, pos.y, cl);
    }

    const float c = cosf(heading.angle);
    const float s = sinf(heading.angle);
    // Forward unit vector in map frame.
    const float fx =  c;
    const float fy =  s;
    // Left unit vector (90° CCW from forward).
    const float lx = -s;
    const float ly =  c;

    for (int32_t i = 0; i < kObsCenterlinePoints; ++i) {
        const int32_t idx = (base_idx + i) % cl.count;
        const float dx = cl.points[idx].x - pos.x;
        const float dy = cl.points[idx].y - pos.y;
        out.points[i][0] = dx * fx + dy * fy;  // forward
        out.points[i][1] = dx * lx + dy * ly;  // lateral
    }
}

}
