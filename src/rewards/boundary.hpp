#pragma once

#include "types.hpp"

namespace madsimple {

class Engine;

// Penalty for being close to or crossing track boundaries.
// Placeholder — always zero until cone-distance logic is added.
inline void boundaryPenaltySystem(Engine &,
                                   const Position & /* pos */,
                                   BoundaryPenalty &out)
{
    out.r = 0.f;
}

}
