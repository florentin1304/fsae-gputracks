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
// distance (m), side (-1 = left boundary, +1 = right boundary, 0 = unused slot).
struct FrontConesObservation {
    float cones[kObsFrontConeCount][4];
};

}
