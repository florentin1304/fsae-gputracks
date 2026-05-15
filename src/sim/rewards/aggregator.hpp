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
    registry.registerComponent<CenterlineProgressState>();
    registry.registerComponent<ProgressReward>();
    registry.registerComponent<BoundaryPenalty>();
    registry.registerComponent<ActionDivergencePenalty>();
    registry.registerComponent<Reward>();
}

inline void exportRewardTensors(madrona::ECSRegistry &registry)
{
    registry.exportColumn<Agent, ProgressReward>(
        (uint32_t)ExportID::ProgressReward);
    registry.exportColumn<Agent, BoundaryPenalty>(
        (uint32_t)ExportID::BoundaryPenalty);
    registry.exportColumn<Agent, ActionDivergencePenalty>(
        (uint32_t)ExportID::ActionDivergencePenalty);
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
