#pragma once

#include "../types.hpp"

namespace madsimple {

// Host-side struct used to initialise each world's Map entity.
// Passed from the Manager into WorldInit and consumed in the Sim constructor.
struct MapData {
    Cone  rightCones[kMaxRightCones];
    int32_t numRightCones;

    Cone  leftCones[kMaxLeftCones];
    int32_t numLeftCones;

    CenterlinePoint centerline[kMaxCenterlinePoints];
    int32_t numCenterlinePoints;

    // Agent spawn pose
    float startX;
    float startY;
    float startHeading;

    // Mid-track checkpoint (50% arc from start on centerline)
    float midCheckpointX;
    float midCheckpointY;
    float checkpointRadius;
};

}
