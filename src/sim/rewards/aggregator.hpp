#pragma once

#include "aggregate.hpp"
#include "action_divergence.hpp"
#include "action_magnitude.hpp"
#include "boundary.hpp"
#include "cone_collision.hpp"
#include "finish.hpp"
#include "progress.hpp"
#include "velocity.hpp"
#include "../sim.hpp"
#include <madrona/registry.hpp>
#include <madrona/taskgraph_builder.hpp>

namespace madsimple {

inline void registerRewardTypes(madrona::ECSRegistry &registry)
{
    registry.registerComponent<CenterlineProgressState>();
    registry.registerComponent<ProgressReward>();
    registry.registerComponent<VelocityReward>();
    registry.registerComponent<BoundaryPenalty>();
    registry.registerComponent<ActionDivergencePenalty>();
    registry.registerComponent<ActionDivergenceState>();
    registry.registerComponent<ActionMagnitudePenalty>();
    registry.registerComponent<ConeCollisionPenalty>();
    registry.registerComponent<FinishReward>();
    registry.registerComponent<Reward>();
}

inline void exportRewardTensors(madrona::ECSRegistry &registry)
{
    registry.exportColumn<Agent, ProgressReward>(
        (uint32_t)ExportID::ProgressReward);
    registry.exportColumn<Agent, VelocityReward>(
        (uint32_t)ExportID::VelocityReward);
    registry.exportColumn<Agent, BoundaryPenalty>(
        (uint32_t)ExportID::BoundaryPenalty);
    registry.exportColumn<Agent, ActionDivergencePenalty>(
        (uint32_t)ExportID::ActionDivergencePenalty);
    registry.exportColumn<Agent, ActionMagnitudePenalty>(
        (uint32_t)ExportID::ActionMagnitudePenalty);
    registry.exportColumn<Agent, ConeCollisionPenalty>(
        (uint32_t)ExportID::ConeCollisionPenalty);
    registry.exportColumn<Agent, FinishReward>(
        (uint32_t)ExportID::FinishReward);
}

inline void buildRewardTaskGraph(madrona::TaskGraphBuilder &builder)
{
    auto progress_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, progressRewardSystem,
            Position, Velocity, CenterlineProgressState, ProgressReward>>({});

    auto velocity_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, velocityRewardSystem,
            Position, Velocity, VelocityReward>>({});

    auto boundary_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, boundaryPenaltySystem,
            OutOfBounds, BoundaryPenalty>>({});

    auto action_div_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, actionDivergencePenaltySystem,
            Action, ActionDivergencePenalty, ActionDivergenceState>>({});

    auto action_mag_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, actionMagnitudePenaltySystem,
            Action, ActionMagnitudePenalty>>({});

    auto cone_collision_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, coneCollisionPenaltySystem,
            Position, Heading, ConeCollisionPenalty>>({});

    auto finish_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, finishRewardSystem,
            LapsComplete, FinishReward>>({});

    builder.addToGraph<
        madrona::ParallelForNode<Engine, aggregateRewardSystem,
            ProgressReward, VelocityReward, BoundaryPenalty,
            ActionDivergencePenalty, ActionMagnitudePenalty, ConeCollisionPenalty,
            FinishReward, Reward>>(
                { progress_node, velocity_node, boundary_node, action_div_node,
                  action_mag_node, cone_collision_node, finish_node });
}

}
