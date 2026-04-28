#pragma once

#include "ego.hpp"
#include "front_cones.hpp"
#include "centerline.hpp"
#include "../sim.hpp"

#include <madrona/registry.hpp>
#include <madrona/taskgraph_builder.hpp>

namespace madsimple {

inline void registerObservationTypes(madrona::ECSRegistry &registry)
{
    registry.registerComponent<EgoObservation>();
    registry.registerComponent<FrontConesObservation>();
    registry.registerComponent<CenterlineObservation>();
}

inline void exportObservationTensors(madrona::ECSRegistry &registry)
{
    registry.exportColumn<Agent, EgoObservation>((uint32_t)ExportID::EgoObservation);
    registry.exportColumn<Agent, FrontConesObservation>(
        (uint32_t)ExportID::FrontConesObservation);
    registry.exportColumn<Agent, CenterlineObservation>(
        (uint32_t)ExportID::CenterlineObservation);
}

// Three parallel systems after movement; all depend only on move_node.
inline void addObservationStage(madrona::TaskGraphBuilder &builder,
                                 madrona::TaskGraphNodeID move_node)
{
    builder.addToGraph<madrona::ParallelForNode<Engine, egoObservationSystem,
        Velocity, BicycleModelState, AngularVelocity, EgoObservation>>({ move_node });

    builder.addToGraph<madrona::ParallelForNode<Engine, frontConesObservationSystem,
        Position, Heading, FrontConesObservation>>({ move_node });

    builder.addToGraph<madrona::ParallelForNode<Engine, centerlineObservationSystem,
        Position, Heading, CenterlineProgressState, CenterlineObservation>>({ move_node });
}

}
