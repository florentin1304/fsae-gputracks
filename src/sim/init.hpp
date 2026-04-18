#pragma once

#include <madrona/sync.hpp>

#include "map/map.hpp"

namespace madsimple {

struct EpisodeManager {
    madrona::AtomicU32 curEpisode;
};

struct WorldInit {
    EpisodeManager   *episodeMgr;
    const MapData    *mapData;
};

}
