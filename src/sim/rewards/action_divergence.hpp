#pragma once

#include "../types.hpp"
#include "types.hpp"

#include <cmath>

namespace madsimple {

class Engine;

// Penalize L1 difference between current and previous raw action.
// Reward is negative: -( |steer_t - steer_{t-1}| + |accel_t - accel_{t-1}| )
inline void actionDivergencePenaltySystem(Engine &,
                                         const Action &action,
                                         ActionDivergencePenalty &penalty,
                                         ActionDivergenceState &state)
{
    const float dsteer = fabsf(action.steering - state.prev_steering);
    const float daccel = fabsf(action.acceleration - state.prev_acceleration);

    penalty.r = -(dsteer + daccel);

    state.prev_steering = action.steering;
    state.prev_acceleration = action.acceleration;
}

}

