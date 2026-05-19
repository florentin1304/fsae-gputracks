#pragma once

#include "aggregate.hpp"
#include "action_divergence.hpp"
#include "boundary.hpp"
#include "cone_collision.hpp"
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
    registry.registerComponent<ConeCollisionPenalty>();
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
    registry.exportColumn<Agent, ConeCollisionPenalty>(
        (uint32_t)ExportID::ConeCollisionPenalty);
}

inline void buildRewardTaskGraph(madrona::TaskGraphBuilder &builder)
{
    auto progress_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, progressRewardSystem,
            Position, Velocity, CenterlineProgressState, ProgressReward>>({});

    auto boundary_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, boundaryPenaltySystem,
            OutOfBounds, BoundaryPenalty>>({});

    auto action_div_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, actionDivergencePenaltySystem,
            Action, ActionDivergencePenalty>>({});

    auto cone_collision_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, coneCollisionPenaltySystem,
            Position, Heading, ConeCollisionPenalty>>({});

    builder.addToGraph<
        madrona::ParallelForNode<Engine, aggregateRewardSystem,
            ProgressReward, BoundaryPenalty, ActionDivergencePenalty,
            ConeCollisionPenalty, Reward>>(
                { progress_node, boundary_node, action_div_node,
                  cone_collision_node });
}

}
