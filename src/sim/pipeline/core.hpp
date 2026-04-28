#pragma once

#include "../types.hpp"
#include <madrona/registry.hpp>

namespace madsimple {

inline void registerCoreAgentTypes(madrona::ECSRegistry &registry)
{
    registry.registerComponent<Reset>();
    registry.registerComponent<CurStep>();
}

inline void exportCoreTensors(madrona::ECSRegistry &registry)
{
    registry.exportColumn<Agent, Reset>((uint32_t)ExportID::Reset);
}

}
