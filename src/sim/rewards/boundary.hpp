#pragma once

#include "types.hpp"
#include "state/types.hpp"

namespace madsimple {

class Engine;

inline void boundaryPenaltySystem(Engine &,
                                   const OutOfBounds &oob,
                                   BoundaryPenalty &out)
{
    out.r = oob.v ? -0.0001f : 0.f;
}

}
