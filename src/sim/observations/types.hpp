#pragma once

#include <madrona/components.hpp>

namespace madsimple {

// Number of nearest in-front cones exposed in observations.
static constexpr int32_t kObsFrontConeCount = 10;

// Packed ego state for policy / logging (world frame + derived speed).
struct EgoObservation {
    float px, py;
    float vx, vy;
    float heading;
    float speed;
};

// Closest cones ahead of the vehicle in the car frame.
// Per cone: forward (m along heading), lateral (m, + = left of heading),
// distance (m), side (-1 = left boundary, +1 = right boundary, 0 = unused slot).
struct FrontConesObservation {
    float cones[kObsFrontConeCount][4];
};

}
