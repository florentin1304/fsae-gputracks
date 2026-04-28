#pragma once

#include <cmath>

#include "../types.hpp"

namespace madsimple::kinematics {

// Vehicle model overview
// ----------------------
// This file implements a lightweight vehicle model suitable for fast simulation:
//
// - Steering and longitudinal acceleration include simple actuator dynamics
//   (first-order lag + rate/jerk limits).
// - Lateral/yaw motion is modeled with a *dynamic bicycle* (single-track) model:
//     state: forward speed u (m/s), lateral velocity v (m/s), yaw rate r (rad/s)
// - Tire forces use a linear cornering stiffness model with saturation via μ·Fz.
// - Combined grip is approximated with a friction circle: ax² + ay² <= (μ g_eff)².
//
// Coordinate frames and sign conventions
// --------------------------------------
// - World frame: +x, +y on the ground plane.
// - Heading θ (rad): 0 points along +x, positive is CCW.
// - Body frame: u forward along heading, v left (CCW 90° from forward).
// - Yaw rate r = θ̇ (rad/s): positive CCW.
// - Steering δ (rad): positive turns the front wheel left (CCW).
// - Action inputs are normalized in [-1, 1] and mapped to physical targets.
//
// Limitations (intentional)
// -------------------------
// - No reverse gear (u is clamped to >= 0).
// - No explicit wheel rotational dynamics, camber effects, or load transfer model.
// - Downforce is an optional simple v² normal-load boost (not a full aero model).
struct BicycleModelParams {
    float dt            = 0.05f;  // seconds per simulation step
    float wheelbase     = 1.53f;  // m, distance between front and rear axles
    float maxSpeed      = 30.0f;  // m/s
    float maxAccel      = 5.0f;   // m/s² per unit of normalised acceleration action
    float maxSteerAngle = 0.52f;  // rad (~30°), maximum front wheel steering angle

    // If true, use a no-slip kinematic bicycle (v = 0, yaw rate from geometry).
    // This disables "drifting" / sideslip by construction.
    bool noSlipKinematic = true;

    // --- Longitudinal resistance ------------------------------------------------
    // Longitudinal resistive acceleration model:
    //   a_resist(v) = cRoll + cDrag * v²
    // Applied as: u += (a_long - a_resist(u)) * dt
    float cRoll = 0.015f;  // TUNABLE W/O DATA // m/s², rolling resistance (approx constant decel)
    float cDrag = 0.015f;  // TUNABLE W/O DATA // 1/m, aerodynamic drag coefficient (decel scales with v²)

    // --- Steering actuator ------------------------------------------------------
    // Steering actuator model (applied steering is stored in BicycleModelState):
    // - steerTimeConstant: first-order lag towards the commanded steering target.
    // - maxSteerRate: hard rate limit in rad/s (after lag).
    float steerTimeConstant = 0.12f;  // s, 0 = no lag
    float maxSteerRate      = 3.0f;   // rad/s

    // Speed-dependent steering limit:
    // Reduce maximum steering angle as speed increases:
    //   δ_max(v) = maxSteerAngle / (1 + steerLimitK * v²)
    // Set steerLimitK = 0 to disable.
    float steerLimitK = 0.003f; // TUNABLE W/O DATA // 1/(m/s)²

    // --- Longitudinal actuator --------------------------------------------------
    // Longitudinal actuator model (applied accel is stored in BicycleModelState):
    // - accelTimeConstant: first-order lag towards commanded acceleration.
    // - maxJerk: hard limit on accel rate of change in m/s³ (limits "jerk").
    float accelTimeConstant = 0.15f;  // s, 0 = no lag
    float maxJerk           = 100.0f; // m/s³

    // --- Dynamic bicycle model -------------------------------------------------
    // Dynamic bicycle model parameters (linear tire model + saturation).
    // - mass and yawInertia affect transient response (how quickly the car yaws / slips).
    // - lf and lr default to half the wheelbase each when set <= 0 (CG centered).
    float mass       = 250.0f;  // kg
    float yawInertia = 120.0f;  // kg·m²
    float lf         = -1.0f;   // m, CG to front axle (<=0 => wheelbase/2)
    float lr         = -1.0f;   // m, CG to rear axle  (<=0 => wheelbase/2)

    // Cornering stiffness (N/rad) for the front/rear axle linear tire model.
    // Larger => more "responsive" in the small-slip regime. These are highly tire/load dependent.
    float corneringStiffFront = 22000.0f;
    float corneringStiffRear  = 24000.0f;

    // Tire-road friction used to saturate lateral forces and to limit combined grip.
    float frictionMu = 3.0f;   // TUNABLE W/O DATA // unitless (higher => more available grip)
    float gravity    = 9.81f;  // m/s²

    // Optional aero downforce approximation:
    // Increase effective normal acceleration with speed:
    //   g_eff(v) = g + downforceCoeff * v²
    // This boosts both lateral and longitudinal limits at higher speed.
    // Set to 0 to disable.
    float downforceCoeff = 0.0f; // 1/m
};

static constexpr BicycleModelParams kDefaultBicycleParams {};

// Advance the vehicle state by one timestep.
//
// Inputs
// ------
// - action.steering      : normalized steering command in [-1, 1]
// - action.acceleration  : normalized accel/brake command in [-1, 1]
//
// State (stored across steps)
// ---------------------------
// - heading.angle (θ)                 : yaw angle in rad
// - ang_vel.yaw_rate (r)              : yaw rate in rad/s
// - vel (world)                       : world-frame velocity (vx, vy) in m/s
// - model_state.steer_angle (δ)        : *applied* steering angle in rad
// - model_state.longitudinal_accel    : *applied* longitudinal accel ax in m/s²
// - model_state.lateral_velocity (v)  : body-frame lateral velocity in m/s
//
// Model equations (high level)
// ----------------------------
// 1) Steering actuator: δ tracks δ_cmd with lag + rate limit + speed-dependent δ_max(u).
// 2) Tire forces (linear + saturation):
//      α_f = atan((v + l_f r)/u) - δ
//      α_r = atan((v - l_r r)/u)
//      F_yf = sat(-C_f α_f, ±μ F_zf)
//      F_yr = sat(-C_r α_r, ±μ F_zr)
// 3) Lateral/yaw dynamics:
//      v̇ = a_y - r u,   where a_y = (F_yf cosδ + F_yr)/m
//      ṙ = (l_f F_yf cosδ - l_r F_yr)/I_z
// 4) Longitudinal dynamics:
//      ax_cmd is limited by combined grip: ax² + ay² <= (μ g_eff)²
//      ax tracks ax_cmd with lag + jerk limit
//      u̇ = ax - (cRoll + cDrag u²)
// 5) Kinematics:
//      θ̇ = r
//      [vx, vy] = R(θ) [u, v]
//      [x, y] integrated from [vx, vy]
//
// On return, pos, vel, heading, ang_vel, and model_state are updated in-place.
inline void stepBicycleModel(Action          &action,
                              Position        &pos,
                              Velocity        &vel,
                              Heading         &heading,
                              AngularVelocity &ang_vel,
                              BicycleModelState &model_state,
                              const BicycleModelParams &p = kDefaultBicycleParams)
{
    // Defensive sanitization: if the host-side action buffer (or any persisted
    // model state) contains NaNs/Infs at episode boundaries, clamp-to-range logic
    // will not recover (fmin/fmax propagate NaNs). Treat non-finite values as 0.
    if (!std::isfinite(action.steering))      action.steering = 0.f;
    if (!std::isfinite(action.acceleration))  action.acceleration = 0.f;
    if (!std::isfinite(model_state.steer_angle))         model_state.steer_angle = 0.f;
    if (!std::isfinite(model_state.longitudinal_accel))  model_state.longitudinal_accel = 0.f;
    if (!std::isfinite(model_state.lateral_velocity))    model_state.lateral_velocity = 0.f;
    if (!std::isfinite(vel.x)) vel.x = 0.f;
    if (!std::isfinite(vel.y)) vel.y = 0.f;
    if (!std::isfinite(heading.angle)) heading.angle = 0.f;
    if (!std::isfinite(ang_vel.yaw_rate)) ang_vel.yaw_rate = 0.f;

    float theta = heading.angle;

    // World->body velocity (u forward, v lateral).
    // The dynamic bicycle model evolves lateral velocity and yaw rate; longitudinal
    // speed is treated as the forward body velocity u.
    const float c = cosf(theta);
    const float s = sinf(theta);
    float u = vel.x * c + vel.y * s;
    float v = model_state.lateral_velocity;

    // Clamp to non-negative forward speed for this simplified model (no reverse).
    u = fmaxf(0.f, u);

    // Steering actuator: filtered + rate-limited steering angle in radians.
    float steer_cmd = fminf(1.f, fmaxf(-1.f, action.steering));
    const float v_for_limit = u;
    const float denom = 1.f + fmaxf(0.f, p.steerLimitK) * v_for_limit * v_for_limit;
    const float delta_max = p.maxSteerAngle / denom;
    const float steer_target = steer_cmd * delta_max;

    float steer_filtered = steer_target;
    if (p.steerTimeConstant > 0.f) {
        const float alpha = p.dt / (p.steerTimeConstant + p.dt);
        steer_filtered = model_state.steer_angle +
            (steer_target - model_state.steer_angle) * alpha;
    }

    const float max_dsteer = fmaxf(0.f, p.maxSteerRate) * p.dt;
    const float dsteer = steer_filtered - model_state.steer_angle;
    if (dsteer >  max_dsteer) model_state.steer_angle += max_dsteer;
    else if (dsteer < -max_dsteer) model_state.steer_angle -= max_dsteer;
    else model_state.steer_angle = steer_filtered;

    // Clamp to speed-limited physical steering limits.
    const float delta = fminf(delta_max, fmaxf(-delta_max, model_state.steer_angle));

    // Dynamic bicycle lateral model (linear tires with saturation).
    const float lf = (p.lf > 0.f) ? p.lf : 0.5f * p.wheelbase;
    const float lr = (p.lr > 0.f) ? p.lr : 0.5f * p.wheelbase;
    const float m  = fmaxf(1e-3f, p.mass);
    const float Iz = fmaxf(1e-3f, p.yawInertia);
    const float mu = fmaxf(0.f, p.frictionMu);
    const float g  = fmaxf(0.f, p.gravity);
    const float g_eff = g + fmaxf(0.f, p.downforceCoeff) * u * u;

    const float L = lf + lr;
    const float amax = mu * g_eff;

    float ay = 0.f;
    float r = ang_vel.yaw_rate;

    if (p.noSlipKinematic) {
        // No sideslip: v is forced to 0 and yaw rate is purely geometric.
        // This removes drift caused by lateral velocity dynamics.
        v = 0.f;
        r = (L > 1e-6f) ? (u / L) * tanf(delta) : 0.f;
        ay = u * r;
        ang_vel.yaw_rate = r;
        theta += r * p.dt;
    } else {
        // Static normal loads (simple distribution between axles).
        const float Fz_f = m * g_eff * (lr / L);
        const float Fz_r = m * g_eff * (lf / L);
        const float Fy_f_max = mu * Fz_f;
        const float Fy_r_max = mu * Fz_r;

        const float u_eps = fmaxf(0.5f, u);
        r = ang_vel.yaw_rate;
        const float alpha_f = atanf((v + lf * r) / u_eps) - delta;
        const float alpha_r = atanf((v - lr * r) / u_eps);

        float Fy_f = -p.corneringStiffFront * alpha_f;
        float Fy_r = -p.corneringStiffRear  * alpha_r;
        Fy_f = fminf(Fy_f_max, fmaxf(-Fy_f_max, Fy_f));
        Fy_r = fminf(Fy_r_max, fmaxf(-Fy_r_max, Fy_r));

        // Lateral acceleration from tire forces (body frame).
        ay = (Fy_f * cosf(delta) + Fy_r) / m;

        // Integrate lateral velocity and yaw rate (dynamic bicycle).
        const float v_dot = ay - r * u;
        const float r_dot = (lf * Fy_f * cosf(delta) - lr * Fy_r) / Iz;

        v += v_dot * p.dt;
        ang_vel.yaw_rate = r + r_dot * p.dt;
        theta += ang_vel.yaw_rate * p.dt;
    }

    // Simple combined-grip approximation:
    // Limit the commanded longitudinal acceleration so that ax² + ay² <= (μ g_eff)².
    float accel_cmd = fminf(1.f, fmaxf(-1.f, action.acceleration));
    float accel_target = accel_cmd * p.maxAccel;
    const float ax_limit = sqrtf(fmaxf(0.f, amax * amax - ay * ay));
    accel_target = fminf(ax_limit, fmaxf(-ax_limit, accel_target));

    // Longitudinal actuator: filtered + jerk-limited acceleration in m/s².
    float accel_filtered = accel_target;
    if (p.accelTimeConstant > 0.f) {
        // Stable first-order discretization: x += (u - x) * (dt / (tau + dt))
        const float alpha = p.dt / (p.accelTimeConstant + p.dt);
        accel_filtered = model_state.longitudinal_accel +
            (accel_target - model_state.longitudinal_accel) * alpha;
    }

    const float max_da = fmaxf(0.f, p.maxJerk) * p.dt;
    const float da = accel_filtered - model_state.longitudinal_accel;
    if (da >  max_da) model_state.longitudinal_accel += max_da;
    else if (da < -max_da) model_state.longitudinal_accel -= max_da;
    else model_state.longitudinal_accel = accel_filtered;

    // Longitudinal dynamics: integrate speed from (actuated accel - resistance).
    const float resist = fmaxf(0.f, p.cRoll) + fmaxf(0.f, p.cDrag) * u * u;
    u += (model_state.longitudinal_accel - resist) * p.dt;
    u  = fminf(p.maxSpeed, fmaxf(0.f, u));

    // Store updated lateral velocity state.
    model_state.lateral_velocity = v;

    // Body->world velocity from updated heading.
    const float c2 = cosf(theta);
    const float s2 = sinf(theta);
    vel.x = u * c2 - v * s2;
    vel.y = u * s2 + v * c2;

    // Integrate rear-axle position.
    pos.x += vel.x * p.dt;
    pos.y += vel.y * p.dt;

    heading.angle = theta;
}

}  // namespace madsimple::kinematics
