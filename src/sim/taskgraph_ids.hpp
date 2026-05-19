#pragma once

#include <cstdint>

namespace madsimple {

enum class TaskGraphID : uint32_t {
    State = 0,
    Reward = 1,
    DoneEval = 2,
    Reset = 3,
    Observation = 4,
    Count,
};

}
