#pragma once

#include "movement.hpp"
#include "sim.hpp"
#include <madrona/registry.hpp>
#include <madrona/taskgraph_builder.hpp>

namespace madsimple {

inline void registerMovementTypes(madrona::ECSRegistry &registry)
{
    registry.registerComponent<Action>();
    registry.registerComponent<Position>();
    registry.registerComponent<Velocity>();
    registry.registerComponent<Heading>();
}

inline void exportMovementTensors(madrona::ECSRegistry &registry)
{
    registry.exportColumn<Agent, Action>((uint32_t)ExportID::Action);
    registry.exportColumn<Agent, Position>((uint32_t)ExportID::Position);
    registry.exportColumn<Agent, Velocity>((uint32_t)ExportID::Velocity);
    registry.exportColumn<Agent, Heading>((uint32_t)ExportID::Heading);
}

inline madrona::TaskGraphNodeID addMovementStage(madrona::TaskGraphBuilder &builder)
{
    return builder.addToGraph<madrona::ParallelForNode<Engine, movementSystem,
        Action, Position, Velocity, Heading>>({});
}

}
