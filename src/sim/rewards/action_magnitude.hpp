#pragma once

#include "../types.hpp"
#include "types.hpp"

#include <cmath>

namespace madsimple {

class Engine;

// Penalize L1 magnitude of the current raw action (steer + accel in [-1, 1]).
// More negative when actions are larger in magnitude.
inline void actionMagnitudePenaltySystem(Engine &,
                                         const Action &action,
                                         ActionMagnitudePenalty &penalty)
{
    penalty.r = -(fabsf(action.steering) + fabsf(action.acceleration));
}

}
