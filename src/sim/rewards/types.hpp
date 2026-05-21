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

// Signed forward speed along the track, in km/h (positive = forward).
struct VelocityReward {
    float r;
};

// Penalty for proximity to / crossing track boundaries.
struct BoundaryPenalty {
    float r;
};

// Penalty for changing raw actions between consecutive steps (exported, 1 float).
// More negative when actions change more.
struct ActionDivergencePenalty {
    float r;
};

// Previous-step actions for divergence; not exported (must stay 4 bytes / agent).
struct ActionDivergenceState {
    float prev_steering;
    float prev_acceleration;
};

// Penalty for large raw actions (exported, 1 float). More negative when |a| is larger.
struct ActionMagnitudePenalty {
    float r;
};

// Penalty for driving within collision range of a track cone.
struct ConeCollisionPenalty {
    float r;
};

// Sparse bonus when the target lap count is reached (raw 1 on finish step).
struct FinishReward {
    float r;
};

}
