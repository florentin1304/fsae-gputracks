#pragma once

#include "aggregate.hpp"
#include "out_of_bounds.hpp"
#include "step_limit.hpp"
#include "sim.hpp"
#include <madrona/registry.hpp>
#include <madrona/taskgraph_builder.hpp>

namespace madsimple {

inline void registerDoneTypes(madrona::ECSRegistry &registry)
{
    registry.registerComponent<Done>();
    registry.registerComponent<StepLimitReached>();
    registry.registerComponent<OutOfBounds>();
}

inline void exportDoneTensors(madrona::ECSRegistry &registry)
{
    registry.exportColumn<Agent, Done>((uint32_t)ExportID::Done);
}

inline void addDoneStage(madrona::TaskGraphBuilder &builder,
                         madrona::TaskGraphNodeID reward_node)
{
    auto step_limit_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, stepLimitSystem,
            CurStep, StepLimitReached>>({ reward_node });

    auto oob_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, outOfBoundsSystem,
            Position, OutOfBounds>>({ reward_node });

    builder.addToGraph<madrona::ParallelForNode<Engine, aggregateDoneSystem,
        Reset, StepLimitReached, OutOfBounds,
        Position, Velocity, Heading, Action, CurStep, CenterlineProgressState, Done>>(
            { step_limit_node, oob_node });
}

}
