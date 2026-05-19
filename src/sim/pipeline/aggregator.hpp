#pragma once

#include "core.hpp"
#include "world_init.hpp"
#include "../dones/aggregator.hpp"
#include "../map/aggregator.hpp"
#include "../state/aggregator.hpp"
#include "../observations/aggregator.hpp"
#include "../rewards/aggregator.hpp"
#include "../taskgraph_ids.hpp"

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

    inline void setupTaskGraphs(madrona::TaskGraphManager &taskgraph_mgr,
                                 const Sim::Config &)
    {
        buildStateTaskGraph(
            taskgraph_mgr.init((uint32_t)TaskGraphID::State));
        buildRewardTaskGraph(
            taskgraph_mgr.init((uint32_t)TaskGraphID::Reward));
        buildDoneEvalTaskGraph(
            taskgraph_mgr.init((uint32_t)TaskGraphID::DoneEval));
        buildResetTaskGraph(
            taskgraph_mgr.init((uint32_t)TaskGraphID::Reset));
        buildObservationTaskGraph(
            taskgraph_mgr.init((uint32_t)TaskGraphID::Observation));
    }

    }  // namespace pipeline
}  // namespace madsimple
