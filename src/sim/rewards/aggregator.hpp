#pragma once

#include "aggregate.hpp"
#include "boundary.hpp"
#include "progress.hpp"
#include "../sim.hpp"
#include <madrona/registry.hpp>
#include <madrona/taskgraph_builder.hpp>

namespace madsimple {

inline void registerRewardTypes(madrona::ECSRegistry &registry)
{
    registry.registerComponent<Reward>();
    registry.registerComponent<CenterlineProgressState>();
    registry.registerComponent<ProgressReward>();
    registry.registerComponent<BoundaryPenalty>();
}

inline void exportRewardTensors(madrona::ECSRegistry &registry)
{
    registry.exportColumn<Agent, Reward>((uint32_t)ExportID::Reward);
}

inline madrona::TaskGraphNodeID addRewardStage(
    madrona::TaskGraphBuilder &builder,
    madrona::TaskGraphNodeID move_node)
{
    auto progress_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, progressRewardSystem,
            Position, Velocity, CenterlineProgressState, ProgressReward>>({ move_node });

    auto boundary_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, boundaryPenaltySystem,
            OutOfBounds, BoundaryPenalty>>({ move_node });

    return builder.addToGraph<
        madrona::ParallelForNode<Engine, aggregateRewardSystem,
            ProgressReward, BoundaryPenalty, Reward>>(
                { progress_node, boundary_node });
}

}
