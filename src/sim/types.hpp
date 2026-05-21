#pragma once

#include <madrona/components.hpp>

#include "rewards/types.hpp"
#include "dones/types.hpp"
#include "observations/types.hpp"
#include "state/types.hpp"

namespace madsimple {

static constexpr int32_t kMaxRightCones = 500;
static constexpr int32_t kMaxLeftCones  = 500;
static constexpr int32_t kMaxCenterlinePoints = 10000;

enum class ExportID : uint32_t {
    Reset,
    Action,
    Position,  // [x, y]       float32[2]
    Velocity,  // [vx, vy]     float32[2]
    Heading,   // [angle]      float32[1]
    EgoObservation,         // [4]  float32  speed, acceleration, steering, yaw_rate
    FrontConesObservation,  // [24,4] float32  forward,lateral,dist,category
    CenterlineObservation,  // [50,2] float32  forward,lateral  (next 50 centerline pts)
    ProgressReward,         // [W, 1]  float32  (weighted sum in Python)
    VelocityReward,         // [W, 1]  float32  forward speed in km/h
    BoundaryPenalty,        // [W, 1]  float32
    ActionDivergencePenalty,// [W, 1]  float32
    ActionMagnitudePenalty, // [W, 1]  float32
    ConeCollisionPenalty,   // [W, 1]  float32
    FinishReward,           // [W, 1]  float32
    StepLimitReached,       // [W, 1]  int32   (masked OR in Python)
    LapsComplete,           // [W, 1]  int32
    OutOfBounds,            // [W, 1]  int32
    Done,
    LapCount,
    NumExports,
};

// ---- Agent components -------------------------------------------------------

struct Reset {
    int32_t resetNow;
};

// Continuous actions: both values expected in [-1, 1]
struct Action {
    float steering;      // negative = left, positive = right
    float acceleration;  // negative = brake/reverse, positive = accelerate
};

struct Position {
    float x, y;
};

// Absolute velocity in map (world) coordinates
struct Velocity {
    float x, y;
};

// Car orientation in radians (0 = pointing in +x direction)
struct Heading {
    float angle;
};

// Yaw rate in rad/s (positive = turning left / CCW).
struct AngularVelocity {
    float yaw_rate;
};

// Persistent state for the kinematic bicycle model actuator filters.
// This is kept as an ECS component so steering/accel realism can be added
// without changing the rest of the simulation state representation.
struct BicycleModelState {
    // Actual applied front wheel steering angle in radians (after lag/rate limit).
    float steer_angle;

    // Actual applied longitudinal acceleration in m/s² (after lag/jerk limit).
    float longitudinal_accel;

    // Body-frame lateral velocity v in m/s.
    // Used by the dynamic bicycle model (lateral dynamics + yaw inertia).
    float lateral_velocity;
};

struct CurStep {
    uint32_t step;
};

// Closest centerline vertex index from the previous step (arc-length progress).
struct CenterlineProgressState {
    int32_t prev_closest_idx;  // -1 after spawn / reset until first reward tick
};

// ---- Map components ---------------------------------------------------------

struct Cone {
    float x, y;
};

struct RightCones {
    Cone cones[kMaxRightCones];
    int32_t count;
};

struct LeftCones {
    Cone cones[kMaxLeftCones];
    int32_t count;
};

struct CenterlinePoint {
    float x, y;
};

struct Centerline {
    CenterlinePoint points[kMaxCenterlinePoints];
    int32_t count;
};

// ---- Archetypes -------------------------------------------------------------

struct Agent : public madrona::Archetype<
    Reset,
    Action,
    Position,
    Velocity,
    Heading,
    AngularVelocity,
    BicycleModelState,
    Reward,
    Done,
    CurStep,
    CenterlineProgressState,
    ProgressReward,
    VelocityReward,
    BoundaryPenalty,
    ActionDivergencePenalty,
    ActionDivergenceState,
    ActionMagnitudePenalty,
    ConeCollisionPenalty,
    FinishReward,
    StepLimitReached,
    LapProgressState,
    LapsComplete,
    LapCount,
    OutOfBounds,
    EgoObservation,
    FrontConesObservation,
    CenterlineObservation
> {};

struct Map : public madrona::Archetype<
    RightCones,
    LeftCones,
    Centerline
> {};

}
