#pragma once

#include "../dones/types.hpp"
#include "types.hpp"

namespace madsimple {

class Engine;

// Sparse bonus on the step the agent completes the final lap (``LapsComplete`` set
// in the state graph before this reward phase runs).
inline void finishRewardSystem(Engine &,
                               const LapsComplete &laps_complete,
                               FinishReward &out)
{
    out.r = laps_complete.v ? 1.0f : 0.f;
}

}
