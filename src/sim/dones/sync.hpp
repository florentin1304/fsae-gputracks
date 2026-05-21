#pragma once

#include "../types.hpp"

namespace madsimple {

class Engine;

// Task-graph join after step-limit is computed (lap progress runs in the state graph).
// OutOfBounds is already updated in the move stage; this system only establishes
// dependencies before episode reset runs.
inline void syncDoneTermsSystem(Engine &,
                                 const StepLimitReached &step_limit,
                                 const LapsComplete &laps_complete,
                                 const OutOfBounds &oob,
                                 Done &done)
{
    (void)step_limit;
    (void)laps_complete;
    (void)oob;
    done.episodeDone = 0.f;
}

}
