#pragma once

#include "../sim.hpp"
#include "../types.hpp"

#include <cmath>

namespace madsimple {

inline bool inCheckpointZone(float px, float py,
                             float cx, float cy,
                             float radius)
{
    const float dx = px - cx;
    const float dy = py - cy;
    return (dx * dx + dy * dy) < (radius * radius);
}

inline void lapProgressSystem(Engine &ctx,
                              const Position &pos,
                              LapProgressState &lap,
                              LapCount &lap_count,
                              LapsComplete &laps_complete)
{
    const Sim &sim = ctx.data();

    laps_complete.v = 0;

    const bool is_in_middle = inCheckpointZone(
        pos.x, pos.y, sim.midCheckpointX, sim.midCheckpointY, sim.checkpointRadius);
    const bool is_in_start = inCheckpointZone(
        pos.x, pos.y, sim.startX, sim.startY, sim.checkpointRadius);

    if (is_in_middle) {
        lap.was_in_middle = 1;
    }
    if (lap.was_in_middle && is_in_start) {
        lap.was_in_middle = 0;
        lap.laps_completed++;
    }

    lap_count.count = lap.laps_completed;

    if (sim.targetLaps > 0 && lap.laps_completed >= sim.targetLaps) {
        laps_complete.v = 1;
    }
}

}
