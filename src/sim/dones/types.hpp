#pragma once

#include <madrona/components.hpp>

namespace madsimple {

struct Done {
    float episodeDone;
};

// Set to 1 when the step-count limit is reached.
struct StepLimitReached {
    int32_t v;
};

}
