#pragma once

#include "types.hpp"
#include "sim.hpp"

namespace madsimple {

inline void aggregateDoneSystem(Engine &ctx,
                                 Reset            &reset,
                                 const StepLimitReached &step_limit,
                                 const OutOfBounds      &oob,
                                 Position &pos,
                                 Velocity &vel,
                                 Heading  &heading,
                                 CurStep  &episode_step,
                                 CenterlineProgressState &cl_progress,
                                 Done     &done)
{
    const bool episode_done =
        reset.resetNow != 0 || step_limit.v != 0 || oob.v != 0;

    reset.resetNow = 0;

    if (episode_done) {
        const Sim &sim = ctx.data();
        done.episodeDone  = 1.f;
        pos               = Position { sim.startX, sim.startY };
        vel               = Velocity { 0.f, 0.f };
        heading           = Heading  { sim.startHeading };
        episode_step.step = 0;
        cl_progress.prev_closest_idx = -1;
    } else {
        done.episodeDone = 0.f;
        episode_step.step += 1;
    }
}

}
