#pragma once

#include <madrona/components.hpp>

namespace madsimple {

// Final exported reward (aggregated from sub-components below).
struct Reward {
    float r;
};

// Progress along the track (positive = forward).
struct ProgressReward {
    float r;
};

// Penalty for proximity to / crossing track boundaries.
struct BoundaryPenalty {
    float r;
};

}
