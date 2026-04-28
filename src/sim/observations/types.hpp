#pragma once

#include <madrona/components.hpp>

namespace madsimple {

// Number of nearest in-front cones exposed in observations.
static constexpr int32_t kObsFrontConeCount = 15;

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

// Closest cones ahead of the vehicle in the car frame.
// Per cone: forward (m along heading), lateral (m, + = left of heading),
// distance (m), side (-1 = left boundary, +1 = right boundary, 0 = unused slot).
struct FrontConesObservation {
    float cones[kObsFrontConeCount][4];
};

}
