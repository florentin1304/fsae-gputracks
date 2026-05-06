#pragma once

#include "aggregate.hpp"
#include "action_divergence.hpp"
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
    registry.registerComponent<ActionDivergencePenalty>();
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

    auto action_div_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, actionDivergencePenaltySystem,
            Action, ActionDivergencePenalty>>({ move_node });

    return builder.addToGraph<
        madrona::ParallelForNode<Engine, aggregateRewardSystem,
            ProgressReward, BoundaryPenalty, ActionDivergencePenalty, Reward>>(
                { progress_node, boundary_node, action_div_node });
}

}
