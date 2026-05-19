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

// Penalty for changing raw actions between consecutive steps.
// (More negative when actions change more.)
struct ActionDivergencePenalty {
    float r;
    float prev_steering;
    float prev_acceleration;
};

// Penalty for driving within collision range of a track cone.
struct ConeCollisionPenalty {
    float r;
};

}
