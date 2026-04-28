#pragma once

#include <cmath>

#include "../types.hpp"

namespace madsimple::kinematics {

// Tuneable parameters for the kinematic bicycle model.
struct BicycleModelParams {
    float dt            = 0.05f;  // seconds per simulation step
    float wheelbase     = 1.53f;  // m, distance between front and rear axles
    float maxSpeed      = 20.0f;  // m/s
    float maxAccel      = 5.0f;   // m/s² per unit of normalised acceleration action
    float maxSteerAngle = 0.52f;  // rad (~30°), maximum front wheel steering angle
};

static constexpr BicycleModelParams kDefaultBicycleParams {};

// Advance the agent state by one timestep using a kinematic bicycle model
// referenced at the rear axle.
//
// action.steering      — normalised front-wheel angle in [-1, 1]  (negative = left)
// action.acceleration  — normalised throttle           in [-1, 1]  (negative = brake)
//
// Kinematic equations (rear-axle reference point):
//   ẋ = v·cos(θ)
//   ẏ = v·sin(θ)
//   θ̇ = v·tan(δ) / L        ← yaw rate is speed-dependent, unlike a unicycle
//   v̇ = a
//
// On return, pos, vel, and heading are updated in-place.
// The action struct is zeroed so the caller must write a new action each step.
inline void stepBicycleModel(Action          &action,
                              Position        &pos,
                              Velocity        &vel,
                              Heading         &heading,
                              AngularVelocity &ang_vel,
                              const BicycleModelParams &p = kDefaultBicycleParams)
{
    float theta = heading.angle;

    // Project current world-frame velocity onto heading → scalar rear-axle speed.
    float speed = vel.x * cosf(theta) + vel.y * sinf(theta);

    // Longitudinal dynamics: integrate speed from acceleration command.
    float accel_cmd = fminf(1.f, fmaxf(-1.f, action.acceleration));
    speed += accel_cmd * p.maxAccel * p.dt;
    speed  = fminf(p.maxSpeed, fmaxf(0.f, speed));

    // Front-wheel steering angle from normalised command.
    float steer_cmd = fminf(1.f, fmaxf(-1.f, action.steering));
    float delta     = steer_cmd * p.maxSteerAngle;

    // Yaw rate: θ̇ = v·tan(δ) / L  — speed-coupled, this is what makes it a bicycle model.
    const float yaw_rate = speed * tanf(delta) / p.wheelbase;
    ang_vel.yaw_rate = yaw_rate;
    theta += yaw_rate * p.dt;

    // Recompose world-frame velocity from updated speed and heading.
    vel.x = speed * cosf(theta);
    vel.y = speed * sinf(theta);

    // Integrate rear-axle position.
    pos.x += vel.x * p.dt;
    pos.y += vel.y * p.dt;

    heading.angle = theta;

    // Clear action; the caller must write a new one before the next step.
    action = Action { 0.f, 0.f };
}

}  // namespace madsimple::kinematics
