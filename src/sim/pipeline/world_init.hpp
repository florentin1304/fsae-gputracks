#pragma once

#include "../sim.hpp"
#include "../map/aggregator.hpp"

namespace madsimple {

// Shared by spawn and episode reset (see dones/aggregate.hpp): ParallelFor systems
// only get component refs, not an Entity, so they call this instead of resetAgent().
inline void applySpawnPose(Position &pos,
                             Velocity &vel,
                             Heading &heading,
                             AngularVelocity &ang_vel,
                             Action &action,
                             BicycleModelState &model_state,
                             CurStep &episode_step,
                             CenterlineProgressState &cl_progress,
                             float startX,
                             float startY,
                             float startHeading)
{
    pos     = Position { startX, startY };
    vel     = Velocity { 0.f, 0.f };
    heading = Heading { startHeading };
    ang_vel = AngularVelocity { 0.f };
    action  = Action { 0.f, 0.f };
    model_state = BicycleModelState { 0.f, 0.f, 0.f };
    episode_step.step              = 0;
    cl_progress.prev_closest_idx = -1;
}

inline void resetAgent(Engine &ctx,
                       madrona::Entity agent,
                       float startX,
                       float startY,
                       float startHeading)
{
    applySpawnPose(ctx.get<Position>(agent),
                   ctx.get<Velocity>(agent),
                   ctx.get<Heading>(agent),
                   ctx.get<AngularVelocity>(agent),
                   ctx.get<Action>(agent),
                   ctx.get<BicycleModelState>(agent),
                   ctx.get<CurStep>(agent),
                   ctx.get<CenterlineProgressState>(agent),
                   startX,
                   startY,
                   startHeading);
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
    ctx.get<ActionDivergencePenalty>(agent) = ActionDivergencePenalty { 0.f, 0.f, 0.f };
    ctx.get<StepLimitReached>(agent).v   = 0;
    ctx.get<OutOfBounds>(agent).v        = 0;
    ctx.get<EgoObservation>(agent)       = EgoObservation {};
    ctx.get<FrontConesObservation>(agent) = FrontConesObservation {};
    resetAgent(ctx, agent, sim.startX, sim.startY, sim.startHeading);
}

}
