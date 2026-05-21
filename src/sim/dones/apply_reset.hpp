#pragma once

#include "../types.hpp"
#include "../sim.hpp"
#include "../pipeline/world_init.hpp"

namespace madsimple {

// Applies spawn reset when Python sets ``Reset.resetNow`` via ``reset_tensor``.
inline void applyEpisodeResetSystem(Engine &ctx,
                                    Reset &reset,
                                    Position &pos,
                                    Velocity &vel,
                                    Heading &heading,
                                    AngularVelocity &ang_vel,
                                    Action &action,
                                    BicycleModelState &model_state,
                                    CurStep &episode_step,
                                    CenterlineProgressState &cl_progress,
                                    LapProgressState &lap,
                                    LapCount &lap_count,
                                    LapsComplete &laps_complete,
                                    ActionDivergencePenalty &action_div,
                                    ActionDivergenceState &action_div_state,
                                    Done &done)
{
    const bool episode_done = reset.resetNow != 0;
    reset.resetNow = 0;

    if (episode_done) {
        done.episodeDone = 1.f;
        const Sim &sim = ctx.data();
        applySpawnPose(pos, vel, heading, ang_vel, action, model_state, episode_step,
                       cl_progress, sim.startX, sim.startY, sim.startHeading);
        action_div = ActionDivergencePenalty { 0.f };
        action_div_state = ActionDivergenceState { 0.f, 0.f };
        resetLapState(lap, lap_count, laps_complete);
    } else {
        done.episodeDone = 0.f;
        episode_step.step += 1;
    }
}

}
