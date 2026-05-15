#pragma once

#include <madrona/taskgraph_builder.hpp>
#include <madrona/math.hpp>
#include <madrona/custom_context.hpp>

#include "types.hpp"
#include "init.hpp"

namespace madsimple {

class Engine;

struct Sim : public madrona::WorldBase {
    struct Config {
        uint32_t maxEpisodeLength;
        uint32_t targetLaps;
        bool enableViewer;
    };

    static void registerTypes(madrona::ECSRegistry &registry,
                              const Config &cfg);

    static void setupTasks(madrona::TaskGraphManager &taskgraph_mgr,
                           const Config &cfg);

    Sim(Engine &ctx, const Config &cfg, const WorldInit &init);

    EpisodeManager *episodeMgr;
    uint32_t maxEpisodeLength;
    uint32_t targetLaps;

    // Handle to the single Map entity in this world (used for resets)
    madrona::Entity mapEntity;

    // Agent spawn pose
    float startX;
    float startY;
    float startHeading;

    float midCheckpointX;
    float midCheckpointY;
    float checkpointRadius;
};

class Engine : public ::madrona::CustomContext<Engine, Sim> {
    using CustomContext::CustomContext;
};

}
