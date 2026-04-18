#pragma once

#include "sim.hpp"
#include "map/aggregator.hpp"

namespace madsimple {

inline void resetAgent(Engine &ctx,
                       madrona::Entity agent,
                       float startX,
                       float startY,
                       float startHeading)
{
    ctx.get<Position>(agent) = Position { startX, startY };
    ctx.get<Velocity>(agent) = Velocity { 0.f, 0.f };
    ctx.get<Heading>(agent)  = Heading  { startHeading };
    ctx.get<Action>(agent)   = Action   { 0.f, 0.f };
    ctx.get<CurStep>(agent).step = 0;
    ctx.get<CenterlineProgressState>(agent).prev_closest_idx = -1;
}

inline void spawnWorldEntities(Engine &ctx,
                                Sim &sim,
                                const WorldInit &init)
{
    sim.mapEntity = ctx.makeEntity<Map>();
    initMapEntity(ctx, sim.mapEntity, init.mapData);

    madrona::Entity agent = ctx.makeEntity<Agent>();
    ctx.get<Reset>(agent).resetNow       = 0;
    ctx.get<Reward>(agent).r             = 0.f;
    ctx.get<Done>(agent).episodeDone     = 0.f;
    ctx.get<ProgressReward>(agent).r     = 0.f;
    ctx.get<BoundaryPenalty>(agent).r    = 0.f;
    ctx.get<StepLimitReached>(agent).v   = 0;
    ctx.get<OutOfBounds>(agent).v        = 0;
    ctx.get<EgoObservation>(agent)       = EgoObservation {};
    ctx.get<FrontConesObservation>(agent) = FrontConesObservation {};
    resetAgent(ctx, agent, sim.startX, sim.startY, sim.startHeading);
}

}
