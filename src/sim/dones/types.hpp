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

struct LapProgressState {
    uint32_t laps_completed;
    uint8_t was_in_middle;
};

// Set to 1 when laps_completed >= target_laps.
struct LapsComplete {
    int32_t v;
};

struct LapCount {
    uint32_t count;
};

}
