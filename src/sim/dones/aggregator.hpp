#pragma once

#include "apply_reset.hpp"
#include "lap_progress.hpp"
#include "step_limit.hpp"
#include "sync.hpp"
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
    registry.exportColumn<Agent, StepLimitReached>(
        (uint32_t)ExportID::StepLimitReached);
    registry.exportColumn<Agent, LapsComplete>(
        (uint32_t)ExportID::LapsComplete);
    registry.exportColumn<Agent, OutOfBounds>(
        (uint32_t)ExportID::OutOfBounds);
    registry.exportColumn<Agent, Done>((uint32_t)ExportID::Done);
    registry.exportColumn<Agent, LapCount>((uint32_t)ExportID::LapCount);
}

inline void buildDoneEvalTaskGraph(madrona::TaskGraphBuilder &builder)
{
    auto step_limit_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, stepLimitSystem,
            CurStep, StepLimitReached>>({});

    auto lap_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, lapProgressSystem,
            Position, LapProgressState, LapCount, LapsComplete>>(
                { step_limit_node });

    builder.addToGraph<
        madrona::ParallelForNode<Engine, syncDoneTermsSystem,
            StepLimitReached, LapsComplete, OutOfBounds, Done>>(
                { lap_node });
}

inline void buildResetTaskGraph(madrona::TaskGraphBuilder &builder)
{
    builder.addToGraph<madrona::ParallelForNode<Engine, applyEpisodeResetSystem,
        Reset, Position, Velocity, Heading, AngularVelocity, Action,
        BicycleModelState, CurStep, CenterlineProgressState, LapProgressState,
        LapCount, LapsComplete, Done>>({});
}

}
