#pragma once

#include "../types.hpp"

#include <cmath>

namespace madsimple {

class Engine;

inline void egoObservationSystem(Engine &,
                                    const Velocity        &vel,
                                    const Action          &action,
                                    const AngularVelocity &ang_vel,
                                    EgoObservation        &out)
{
    out.speed        = sqrtf(vel.x * vel.x + vel.y * vel.y);
    out.acceleration = action.acceleration;
    out.steering     = action.steering;
    out.yaw_rate     = ang_vel.yaw_rate;
}

}
