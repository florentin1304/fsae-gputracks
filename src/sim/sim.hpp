#pragma once

#include <madrona/taskgraph_builder.hpp>
#include <madrona/math.hpp>
#include <madrona/custom_context.hpp>

#include "types.hpp"
#include "init.hpp"
#include "taskgraph_ids.hpp"

namespace madsimple {

class Engine;

struct Sim : public madrona::WorldBase {
    struct Config {
        uint32_t maxEpisodeLength;
        uint32_t targetLaps;
        bool enableViewer;
        float coneRadius;
        float vehicleLength;
        float vehicleWidth;
        float vehicleRearOverhang;
    };

    static void registerTypes(madrona::ECSRegistry &registry,
                              const Config &cfg);

    static void setupTasks(madrona::TaskGraphManager &taskgraph_mgr,
                           const Config &cfg);

    Sim(Engine &ctx, const Config &cfg, const WorldInit &init);

    EpisodeManager *episodeMgr;
    uint32_t maxEpisodeLength;
    uint32_t targetLaps;

    madrona::Entity mapEntity;

    float startX;
    float startY;
    float startHeading;

    float midCheckpointX;
    float midCheckpointY;
    float checkpointRadius;

    float coneRadius;
    float vehicleLength;
    float vehicleWidth;
    float vehicleRearOverhang;
    float vehicleHalfLength;
    float vehicleHalfWidth;
    float vehicleCenterOffset;
};

class Engine : public ::madrona::CustomContext<Engine, Sim> {
    using CustomContext::CustomContext;
};

}
