#pragma once

#include "../types.hpp"

namespace madsimple {

class Engine;

// Task-graph join after the three parallel reward terms are computed.
// Reads all term components (establishing dependencies) but does not combine
// them here — the weighted sum is applied in Python from exported term tensors.
inline void aggregateRewardSystem(Engine &,
                                   const ProgressReward &progress,
                                   const BoundaryPenalty &boundary,
                                   const ActionDivergencePenalty &action_div,
                                   const ConeCollisionPenalty &cone_collision,
                                   Reward &reward)
{
    (void)progress;
    (void)boundary;
    (void)action_div;
    (void)cone_collision;
    reward.r = 0.f;
}

}
