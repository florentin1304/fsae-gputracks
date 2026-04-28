#pragma once

#include "map.hpp"
#include "../sim.hpp"
#include <madrona/registry.hpp>

#include <cstring>

namespace madsimple {

inline void registerMapTypes(madrona::ECSRegistry &registry)
{
    registry.registerComponent<RightCones>();
    registry.registerComponent<LeftCones>();
    registry.registerComponent<Centerline>();
}

inline void initMapEntity(Engine &ctx,
                          madrona::Entity mapEntity,
                          const MapData *data)
{
    RightCones &rc = ctx.get<RightCones>(mapEntity);
    rc.count = data->numRightCones;
    memcpy(rc.cones, data->rightCones, (size_t)rc.count * sizeof(Cone));

    LeftCones &lc = ctx.get<LeftCones>(mapEntity);
    lc.count = data->numLeftCones;
    memcpy(lc.cones, data->leftCones, (size_t)lc.count * sizeof(Cone));

    Centerline &cl = ctx.get<Centerline>(mapEntity);
    cl.count = data->numCenterlinePoints;
    memcpy(cl.points, data->centerline,
           (size_t)cl.count * sizeof(CenterlinePoint));
}

}
