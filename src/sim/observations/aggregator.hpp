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

inline void buildObservationTaskGraph(madrona::TaskGraphBuilder &builder)
{
    auto ego_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, egoObservationSystem,
            Velocity, BicycleModelState, AngularVelocity, EgoObservation>>({});

    auto cones_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, frontConesObservationSystem,
            Position, Heading, FrontConesObservation>>({});

    auto centerline_node = builder.addToGraph<
        madrona::ParallelForNode<Engine, centerlineObservationSystem,
            Position, Heading, CenterlineProgressState, CenterlineObservation>>({});

    builder.addToGraph<madrona::SortArchetypeNode<Agent, madrona::WorldID>>(
        { ego_node, cones_node, centerline_node });
}

}
