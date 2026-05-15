#pragma once

#include "aggregate.hpp"
#include "lap_progress.hpp"
#include "step_limit.hpp"
#include "../sim.hpp"
#include <madrona/registry.hpp>
#include <madrona/taskgraph_builder.hpp>

namespace madsimple {

inline void registerDoneTypes(madrona::ECSRegistry &registry)
{
    registry.registerComponent<Done>();
    registry.registerComponent<StepLimitReached>();
    registry.registerComponent<LapProgressState>();
    registry.registerComponent<LapsComplete>();
    registry.registerComponent<LapCount>();
}

inline void exportDoneTensors(madrona::ECSRegistry &registry)
{
    registry.exportColumn<Agent, Done>((uint32_t)ExportID::Done);
    registry.exportColumn<Agent, LapCount>((uint32_t)ExportID::LapCount);
}

inline madrona::TaskGraphNodeID addDoneStage(madrona::TaskGraphBuilder &builder,
                                              madrona::TaskGraphNodeID reward_node)
{
    auto step_limit_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, stepLimitSystem,
            CurStep, StepLimitReached>>({ reward_node });

    auto lap_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, lapProgressSystem,
            Position, LapProgressState, LapCount, LapsComplete>>(
                { step_limit_node });

    return builder.addToGraph<madrona::ParallelForNode<Engine, aggregateDoneSystem,
        Reset, StepLimitReached, LapsComplete, OutOfBounds,
        Position, Velocity, Heading, AngularVelocity, Action, BicycleModelState,
        CurStep, CenterlineProgressState, LapProgressState, LapCount, Done>>(
            { lap_node });
}

}
