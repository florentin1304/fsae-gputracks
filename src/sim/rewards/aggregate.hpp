#pragma once

#include "../types.hpp"

namespace madsimple {

class Engine;

inline void aggregateRewardSystem(Engine &,
                                   const ProgressReward &progress,
                                   const BoundaryPenalty &boundary,
                                   const ActionDivergencePenalty &action_div,
                                   Reward &reward)
{
    reward.r = progress.r + boundary.r + action_div.r;
}

}
