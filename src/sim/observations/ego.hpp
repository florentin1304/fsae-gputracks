#pragma once

#include "types.hpp"

#include <cmath>

namespace madsimple {

class Engine;

inline void egoObservationSystem(Engine &,
                                    const Position &pos,
                                    const Velocity &vel,
                                    const Heading &heading,
                                    EgoObservation &out)
{
    out.px = pos.x;
    out.py = pos.y;
    out.vx = vel.x;
    out.vy = vel.y;
    out.heading = heading.angle;
    out.speed =
        sqrtf(vel.x * vel.x + vel.y * vel.y);
}

}
