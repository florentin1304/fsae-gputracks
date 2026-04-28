#pragma once

#include "core.hpp"
#include "world_init.hpp"
#include "../dones/aggregator.hpp"
#include "../map/aggregator.hpp"
#include "../state/aggregator.hpp"
#include "../observations/aggregator.hpp"
#include "../rewards/aggregator.hpp"

#include <madrona/components.hpp>
#include <madrona/taskgraph_builder.hpp>

namespace madsimple {
    namespace pipeline {

    inline void registerAllTypes(madrona::ECSRegistry &registry)
    {
        madrona::base::registerTypes(registry);

        registerCoreAgentTypes(registry);
        registerMapTypes(registry);
        registerStateTypes(registry);
        registerRewardTypes(registry);
        registerDoneTypes(registry);
        registerObservationTypes(registry);

        registry.registerArchetype<Agent>();
        registry.registerArchetype<Map>();

        exportCoreTensors(registry);
        exportStateTensors(registry);
        exportRewardTensors(registry);
        exportDoneTensors(registry);
        exportObservationTensors(registry);
    }

    inline void setupStepTaskGraph(madrona::TaskGraphBuilder &builder)
    {
        madrona::TaskGraphNodeID state_node = addStateStage(builder);
        addObservationStage(builder, state_node);
        madrona::TaskGraphNodeID reward_node = addRewardStage(builder, state_node);
        madrona::TaskGraphNodeID done_node = addDoneStage(builder, reward_node);

        // In GPU mode Madrona initialises worlds in parallel, so entity rows
        // are allocated in non-deterministic order.  Sorting the Agent
        // archetype by WorldID after every step guarantees that exported
        // tensor row i belongs to world i (Madrona skips the sort when
        // nothing has changed, so after the first step it is free).
        builder.addToGraph<madrona::SortArchetypeNode<Agent, madrona::WorldID>>(
            {done_node});
    }

    }  // namespace pipeline
}  // namespace madsimple
