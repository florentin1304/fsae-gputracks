#include "sim.hpp"
#include "pipeline/aggregator.hpp"
#include <madrona/mw_gpu_entry.hpp>

namespace madsimple {

void Sim::registerTypes(madrona::ECSRegistry &registry, const Config &)
{
    pipeline::registerAllTypes(registry);
}

void Sim::setupTasks(madrona::TaskGraphManager &taskgraph_mgr, const Config &cfg)
{
    pipeline::setupTaskGraphs(taskgraph_mgr, cfg);
}

Sim::Sim(Engine &ctx, const Config &cfg, const WorldInit &init)
    : WorldBase(ctx),
      episodeMgr(init.episodeMgr),
      maxEpisodeLength(cfg.maxEpisodeLength),
      targetLaps(cfg.targetLaps),
      startX(init.mapData->startX),
      startY(init.mapData->startY),
      startHeading(init.mapData->startHeading),
      midCheckpointX(init.mapData->midCheckpointX),
      midCheckpointY(init.mapData->midCheckpointY),
      checkpointRadius(init.mapData->checkpointRadius)
{
    spawnWorldEntities(ctx, *this, init);
}

MADRONA_BUILD_MWGPU_ENTRY(Engine, Sim, Sim::Config, WorldInit);

}
