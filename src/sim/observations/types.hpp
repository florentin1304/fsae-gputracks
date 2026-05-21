#pragma once

#include <madrona/components.hpp>

namespace madsimple {

// Max cones in observations: nearest within range and/or ahead of the vehicle.
static constexpr int32_t kObsFrontConeCount = 24;

// Include every cone within this Euclidean distance (m), even behind the car.
static constexpr float kObsConeNearRangeM = 3.f;

// Number of upcoming centerline points exposed in observations.
// At ~0.1 m centerline spacing this covers the next ~5 m of the track.
static constexpr int32_t kObsCenterlinePoints = 50;

// Cone category stored in FrontConesObservation slot [3] (RL one-hot encodes in Python).
enum class ConeObsCategory : int32_t {
    Unknown = 0,
    Left    = 1,
    Right   = 2,
    Orange  = 3,
};

static constexpr float kConeObsCategoryUnknown = 0.f;
static constexpr float kConeObsCategoryLeft     = 1.f;
static constexpr float kConeObsCategoryRight    = 2.f;
static constexpr float kConeObsCategoryOrange   = 3.f;

// Pure ego-frame state: scalar speed, last applied controls, and yaw rate.
struct EgoObservation {
    float speed;
    float acceleration;
    float steering;
    float yaw_rate;
};

// Next kObsCenterlinePoints centerline vertices expressed in the car's
// ego frame (forward = along heading, lateral = 90° CCW from forward).
// Points are ordered from closest-ahead to farthest and wrap around the
// closed loop.  Each entry: [forward_m, lateral_m].
struct CenterlineObservation {
    float points[kObsCenterlinePoints][2];
};

// Closest cones within range and/or ahead of the vehicle, in the car frame.
// Per cone: forward (m along heading), lateral (m, + = left of heading),
// distance (m), category (ConeObsCategory as float; 0 = unused slot).
struct FrontConesObservation {
    float cones[kObsFrontConeCount][4];
};

}
