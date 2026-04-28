#pragma once

#include "../types.hpp"
#include "../sim.hpp"

namespace madsimple {

// Check whether the per-world step-count limit has been reached.
inline void stepLimitSystem(Engine &ctx,
                             const CurStep &step,
                             StepLimitReached &out)
{
    const Sim &sim = ctx.data();
    out.v = (sim.maxEpisodeLength != 0 &&
             step.step >= sim.maxEpisodeLength - 1) ? 1 : 0;
}

}
