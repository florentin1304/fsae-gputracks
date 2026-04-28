#pragma once

#include "../types.hpp"

namespace madsimple {

class Engine;

inline void aggregateRewardSystem(Engine &,
                                   const ProgressReward &progress,
                                   const BoundaryPenalty &boundary,
                                   Reward &reward)
{
    reward.r = progress.r + boundary.r;
}

}
