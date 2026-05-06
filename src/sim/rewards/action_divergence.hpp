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
                                         ActionDivergencePenalty &out)
{
    const float dsteer = fabsf(action.steering - out.prev_steering);
    const float daccel = fabsf(action.acceleration - out.prev_acceleration);

    out.r = -0.1f * (dsteer + daccel);

    // Update for next frame.
    out.prev_steering = action.steering;
    out.prev_acceleration = action.acceleration;
}

}

