#pragma once

#include "ego.hpp"
#include "front_cones.hpp"
#include "sim.hpp"

#include <madrona/registry.hpp>
#include <madrona/taskgraph_builder.hpp>

namespace madsimple {

inline void registerObservationTypes(madrona::ECSRegistry &registry)
{
    registry.registerComponent<EgoObservation>();
    registry.registerComponent<FrontConesObservation>();
}

inline void exportObservationTensors(madrona::ECSRegistry &registry)
{
    registry.exportColumn<Agent, EgoObservation>((uint32_t)ExportID::EgoObservation);
    registry.exportColumn<Agent, FrontConesObservation>(
        (uint32_t)ExportID::FrontConesObservation);
}

// Two parallel systems after movement; both only depend on move_node.
inline void addObservationStage(madrona::TaskGraphBuilder &builder,
                                 madrona::TaskGraphNodeID move_node)
{
    builder.addToGraph<madrona::ParallelForNode<Engine, egoObservationSystem,
        Position, Velocity, Heading, EgoObservation>>({ move_node });

    builder.addToGraph<madrona::ParallelForNode<Engine, frontConesObservationSystem,
        Position, Heading, FrontConesObservation>>({ move_node });
}

}
