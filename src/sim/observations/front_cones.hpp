#pragma once

#include "../types.hpp"
#include "../sim.hpp"
#include "../utils/top_k_smallest.hpp"

#include <cmath>

namespace madsimple {

// Forward = along heading; lateral = to the left of forward (+ = cone is on the left side
// of the velocity heading line in map space).
inline void frontConesObservationSystem(Engine &ctx,
                                         const Position &pos,
                                         const Heading &heading,
                                         FrontConesObservation &out)
{
    for (int32_t i = 0; i < kObsFrontConeCount; ++i) {
        out.cones[i][0] = 0.f;
        out.cones[i][1] = 0.f;
        out.cones[i][2] = 0.f;
        out.cones[i][3] = kConeObsCategoryUnknown;
    }

    const Sim &sim = ctx.data();
    const RightCones &rc = ctx.get<RightCones>(sim.mapEntity);
    const LeftCones &lc = ctx.get<LeftCones>(sim.mapEntity);

    const float c = cosf(heading.angle);
    const float s = sinf(heading.angle);
    // Unit forward (map frame).
    const float fx = c;
    const float fy = s;
    // Unit left (perpendicular, 90° CCW from forward).
    const float lx = -s;
    const float ly = c;

    // Payload for observation; ordering is by Euclidean distance only (below).
    struct FrontConePayload {
        float forward;
        float lateral;
        float category;
    };

    utils::TopKSmallest<FrontConePayload, kObsFrontConeCount> nearest;

    auto consider = [&](const Cone *cones, int32_t count, float boundary_category) {
        for (int32_t i = 0; i < count; ++i) {
            float dx = cones[i].x - pos.x;
            float dy = cones[i].y - pos.y;
            float dist = sqrtf(dx * dx + dy * dy);
            // Ego forward = world offset projected onto heading (not world Δx).
            float forward = dx * fx + dy * fy;
            const bool in_front = forward > 1e-3f;
            const bool in_range = dist <= kObsConeNearRangeM;
            if (!in_front && !in_range) {
                continue;
            }
            float lateral = dx * lx + dy * ly;
            const float category = (i < 2)
                ? kConeObsCategoryOrange
                : boundary_category;
            nearest.offer(FrontConePayload { forward, lateral, category }, dist);
        }
    };

    consider(lc.cones, lc.count, kConeObsCategoryLeft);
    consider(rc.cones, rc.count, kConeObsCategoryRight);

    if (nearest.empty()) {
        return;
    }

    nearest.sort_by_key_ascending();

    for (int32_t k = 0; k < nearest.size(); ++k) {
        const FrontConePayload &p = nearest[k];
        out.cones[k][0] = p.forward;
        out.cones[k][1] = p.lateral;
        out.cones[k][2] = nearest.sort_key(k);
        out.cones[k][3] = p.category;
    }
}

}
