#pragma once

#include "../types.hpp"
#include "../sim.hpp"
#include "../pipeline/world_init.hpp"

namespace madsimple {

inline void aggregateDoneSystem(Engine &ctx,
                                 Reset            &reset,
                                 const StepLimitReached &step_limit,
                                 LapsComplete           &laps_complete,
                                 const OutOfBounds      &oob,
                                 Position &pos,
                                 Velocity &vel,
                                 Heading  &heading,
                                 AngularVelocity &ang_vel,
                                 Action   &action,
                                 BicycleModelState &model_state,
                                 CurStep  &episode_step,
                                 CenterlineProgressState &cl_progress,
                                 LapProgressState &lap,
                                 LapCount &lap_count,
                                 Done     &done)
{
    const bool episode_done =
        reset.resetNow != 0 || step_limit.v != 0 || laps_complete.v != 0 ||
        oob.v != 0;

    reset.resetNow = 0;

    if (episode_done) {
        const Sim &sim = ctx.data();
        done.episodeDone = 1.f;
        applySpawnPose(pos, vel, heading, ang_vel, action, model_state, episode_step, cl_progress,
                       sim.startX, sim.startY, sim.startHeading);
        resetLapState(lap, lap_count, laps_complete);
    } else {
        done.episodeDone = 0.f;
        episode_step.step += 1;
    }
}

}
