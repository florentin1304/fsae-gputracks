#pragma once

#include <madrona/components.hpp>

namespace madsimple {

// Set to 1 when the agent leaves the track boundaries.
struct OutOfBounds {
    int32_t v;
};

}
