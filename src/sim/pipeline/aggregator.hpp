#pragma once

#include "core.hpp"
#include "world_init.hpp"
#include "dones/aggregator.hpp"
#include "map/aggregator.hpp"
#include "movement/aggregator.hpp"
#include "observations/aggregator.hpp"
#include "rewards/aggregator.hpp"

#include <madrona/components.hpp>
#include <madrona/taskgraph_builder.hpp>

namespace madsimple {
    namespace pipeline {

    inline void registerAllTypes(madrona::ECSRegistry &registry)
    {
        madrona::base::registerTypes(registry);

        registerCoreAgentTypes(registry);
        registerMapTypes(registry);
        registerMovementTypes(registry);
        registerRewardTypes(registry);
        registerDoneTypes(registry);
        registerObservationTypes(registry);

        registry.registerArchetype<Agent>();
        registry.registerArchetype<Map>();

        exportCoreTensors(registry);
        exportMovementTensors(registry);
        exportRewardTensors(registry);
        exportDoneTensors(registry);
        exportObservationTensors(registry);
    }

    inline void setupStepTaskGraph(madrona::TaskGraphBuilder &builder)
    {
        madrona::TaskGraphNodeID move_node = addMovementStage(builder);
        addObservationStage(builder, move_node);
        madrona::TaskGraphNodeID reward_node = addRewardStage(builder, move_node);
        addDoneStage(builder, reward_node);
    }

    }  // namespace pipeline
}  // namespace madsimple
