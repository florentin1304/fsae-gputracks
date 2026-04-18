#pragma once

#include <cmath>

#include "../types.hpp"

namespace madsimple::kinematics {

// Tuneable parameters for the kinematic bicycle model.
struct BicycleModelParams {
    float dt           = 0.05f;   // seconds per simulation step
    float maxSpeed     = 20.0f;   // m/s
    float maxAccel     = 5.0f;    // m/s² per unit of normalised acceleration action
    float maxSteerRate = 1.5f;    // rad/s per unit of normalised steering action
};

static constexpr BicycleModelParams kDefaultBicycleParams {};

// Advance the agent state by one timestep using a kinematic bicycle model.
//
// action.steering      — normalised steering  in [-1, 1]  (negative = left)
// action.acceleration  — normalised throttle  in [-1, 1]  (negative = brake)
//
// On return, pos, vel, and heading are updated in-place.
// The action struct is zeroed so the caller must write a new action each step.
inline void stepBicycleModel(Action   &action,
                              Position &pos,
                              Velocity &vel,
                              Heading  &heading,
                              const BicycleModelParams &p = kDefaultBicycleParams)
{
    float theta = heading.angle;

    // Project current absolute velocity onto heading direction → scalar speed.
    float speed = vel.x * cosf(theta) + vel.y * sinf(theta);

    // Update speed from acceleration command (clamped to [-1, 1]).
    float accel_cmd = fminf(1.f, fmaxf(-1.f, action.acceleration));
    speed += accel_cmd * p.maxAccel * p.dt;
    speed  = fminf(p.maxSpeed, fmaxf(-p.maxSpeed, speed));

    // Update heading from steering command (clamped to [-1, 1]).
    float steer_cmd = fminf(1.f, fmaxf(-1.f, action.steering));
    theta += steer_cmd * p.maxSteerRate * p.dt;

    // Recompute absolute velocity from updated scalar speed and heading.
    vel.x = speed * cosf(theta);
    vel.y = speed * sinf(theta);

    // Integrate position.
    pos.x += vel.x * p.dt;
    pos.y += vel.y * p.dt;

    heading.angle = theta;

    // Clear action; the caller must write a new one before the next step.
    action = Action { 0.f, 0.f };
}

}  // namespace madsimple::kinematics
