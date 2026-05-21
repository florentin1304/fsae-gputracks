#pragma once

#include "movement.hpp"
#include "out_of_bounds.hpp"
#include "../dones/lap_progress.hpp"
#include "../sim.hpp"
#include <madrona/registry.hpp>
#include <madrona/taskgraph_builder.hpp>

namespace madsimple {

inline void registerStateTypes(madrona::ECSRegistry &registry)
{
    registry.registerComponent<Action>();
    registry.registerComponent<Position>();
    registry.registerComponent<Velocity>();
    registry.registerComponent<Heading>();
    registry.registerComponent<AngularVelocity>();
    registry.registerComponent<BicycleModelState>();
    registry.registerComponent<OutOfBounds>();
}

inline void exportStateTensors(madrona::ECSRegistry &registry)
{
    registry.exportColumn<Agent, Action>((uint32_t)ExportID::Action);
    registry.exportColumn<Agent, Position>((uint32_t)ExportID::Position);
    registry.exportColumn<Agent, Velocity>((uint32_t)ExportID::Velocity);
    registry.exportColumn<Agent, Heading>((uint32_t)ExportID::Heading);
}

inline void buildStateTaskGraph(madrona::TaskGraphBuilder &builder)
{
    auto move_node = builder.addToGraph<madrona::ParallelForNode<Engine, movementSystem,
        Action, Position, Velocity, Heading, AngularVelocity, BicycleModelState>>({});

    auto oob_node = builder.addToGraph<madrona::ParallelForNode<Engine, outOfBoundsSystem,
        Position, OutOfBounds>>({ move_node });

    builder.addToGraph<madrona::ParallelForNode<Engine, lapProgressSystem,
        Position, LapProgressState, LapCount, LapsComplete>>({ oob_node });
}

}
