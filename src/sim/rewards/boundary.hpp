#pragma once

#include "../types.hpp"
#include "../state/types.hpp"

namespace madsimple {

class Engine;

inline void boundaryPenaltySystem(Engine &,
                                   const OutOfBounds &oob,
                                   BoundaryPenalty &out)
{
    out.r = oob.v ? -100.0f : 0.f;
}

}
