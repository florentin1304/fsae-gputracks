#pragma once

#include "../types.hpp"

#include <cmath>

namespace madsimple {

class Engine;

inline void egoObservationSystem(Engine &,
                                    const Velocity        &vel,
                                    const BicycleModelState &model_state,
                                    const AngularVelocity &ang_vel,
                                    EgoObservation        &out)
{
    out.speed        = sqrtf(vel.x * vel.x + vel.y * vel.y);
    out.acceleration = model_state.longitudinal_accel;
    out.steering     = model_state.steer_angle;
    out.yaw_rate     = ang_vel.yaw_rate;
}

}
