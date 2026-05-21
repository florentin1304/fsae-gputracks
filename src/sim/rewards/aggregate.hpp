#pragma once

#include "../types.hpp"

namespace madsimple {

class Engine;

// Task-graph join after the three parallel reward terms are computed.
// Reads all term components (establishing dependencies) but does not combine
// them here — the weighted sum is applied in Python from exported term tensors.
inline void aggregateRewardSystem(Engine &,
                                   const ProgressReward &progress,
                                   const VelocityReward &velocity,
                                   const BoundaryPenalty &boundary,
                                   const ActionDivergencePenalty &action_div,
                                   const ActionMagnitudePenalty &action_mag,
                                   const ConeCollisionPenalty &cone_collision,
                                   const FinishReward &finish,
                                   Reward &reward)
{
    (void)progress;
    (void)velocity;
    (void)boundary;
    (void)action_div;
    (void)action_mag;
    (void)cone_collision;
    (void)finish;
    reward.r = 0.f;
}

}
