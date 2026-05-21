#include "mgr.hpp"
#include "sim.hpp"
#include "track_loader.hpp"

#include <madrona/utils.hpp>
#include <madrona/importer.hpp>
#include <madrona/mw_cpu.hpp>
#include <madrona/crash.hpp>

#ifdef MADRONA_CUDA_SUPPORT
#include <madrona/mw_gpu.hpp>
#include <madrona/cuda_utils.hpp>
#endif

#include <array>
#include <cstring>
#include <vector>

using namespace madrona;
using namespace madrona::py;

namespace madsimple {

static constexpr uint32_t kNumTaskGraphs = (uint32_t)TaskGraphID::Count;

static std::vector<MapData> loadAllMaps(const std::string &tracks_dir,
                                        uint32_t num_worlds)
{
    uint32_t num_tracks = countAvailableTracks(tracks_dir);
    if (num_tracks == 0) {
        FATAL("No track directories found in: %s", tracks_dir.c_str());
    }

    std::vector<MapData> maps;
    maps.reserve(num_worlds);
    for (uint32_t i = 0; i < num_worlds; i++) {
        maps.push_back(loadTrack(tracks_dir, i % num_tracks));
    }
    return maps;
}

struct Manager::Impl {
    Config cfg;
    EpisodeManager *episodeMgr;
    MapData *mapDataArray;

    inline Impl(const Config &c,
                EpisodeManager *ep_mgr,
                MapData *map_array)
        : cfg(c),
          episodeMgr(ep_mgr),
          mapDataArray(map_array)
    {}

    inline virtual ~Impl() {}

    virtual void runTaskGraph(uint32_t graph_id) = 0;
    virtual Tensor exportTensor(ExportID slot, TensorElementType type,
                                Span<const int64_t> dims) = 0;

    static inline Impl * init(const Config &cfg);
};

struct Manager::CPUImpl final : Manager::Impl {
    using ExecT = TaskGraphExecutor<Engine, Sim, Sim::Config, WorldInit>;
    ExecT cpuExec;

    inline CPUImpl(const Manager::Config &mgr_cfg,
                   const Sim::Config &sim_cfg,
                   EpisodeManager *episode_mgr,
                   MapData *map_array,
                   WorldInit *world_inits)
        : Impl(mgr_cfg, episode_mgr, map_array),
          cpuExec({
                  .numWorlds = mgr_cfg.numWorlds,
                  .numExportedBuffers = (uint32_t)ExportID::NumExports,
              }, sim_cfg, world_inits, kNumTaskGraphs)
    {}

    inline virtual ~CPUImpl() final {
        delete episodeMgr;
        delete[] mapDataArray;
    }

    inline virtual void runTaskGraph(uint32_t graph_id) final
    {
        cpuExec.runTaskGraph(graph_id);
    }

    inline virtual Tensor exportTensor(ExportID slot,
                                       TensorElementType type,
                                       Span<const int64_t> dims) final
    {
        void *dev_ptr = cpuExec.getExported((uint32_t)slot);
        return Tensor(dev_ptr, type, dims, Optional<int>::none());
    }
};

#ifdef MADRONA_CUDA_SUPPORT
struct Manager::GPUImpl final : Manager::Impl {
    MWCudaExecutor gpuExec;
    std::array<MWCudaLaunchGraph, kNumTaskGraphs> launchGraphs;

    inline GPUImpl(CUcontext cu_ctx,
                   const Manager::Config &mgr_cfg,
                   const Sim::Config &sim_cfg,
                   EpisodeManager *episode_mgr,
                   MapData *gpu_map_array,
                   WorldInit *world_inits)
        : Impl(mgr_cfg, episode_mgr, gpu_map_array),
          gpuExec({
                  .worldInitPtr = world_inits,
                  .numWorldInitBytes = sizeof(WorldInit),
                  .userConfigPtr = (void *)&sim_cfg,
                  .numUserConfigBytes = sizeof(Sim::Config),
                  .numWorldDataBytes = sizeof(Sim),
                  .worldDataAlignment = alignof(Sim),
                  .numWorlds = mgr_cfg.numWorlds,
                  .numTaskGraphs = kNumTaskGraphs,
                  .numExportedBuffers = (uint32_t)ExportID::NumExports,
              }, {
                  { SIMPLE_SRC_LIST },
                  { SIMPLE_COMPILE_FLAGS },
                  CompileConfig::OptMode::LTO,
              }, cu_ctx)
    {
        for (uint32_t i = 0; i < kNumTaskGraphs; i++) {
            launchGraphs[i] = gpuExec.buildLaunchGraph(i);
        }
    }

    inline virtual ~GPUImpl() final {
        REQ_CUDA(cudaFree(episodeMgr));
        REQ_CUDA(cudaFree(mapDataArray));
    }

    inline virtual void runTaskGraph(uint32_t graph_id) final
    {
        gpuExec.run(launchGraphs[graph_id]);
    }

    virtual inline Tensor exportTensor(ExportID slot, TensorElementType type,
                                       Span<const int64_t> dims) final
    {
        void *dev_ptr = gpuExec.getExported((uint32_t)slot);
        return Tensor(dev_ptr, type, dims, cfg.gpuID);
    }
};
#endif

static HeapArray<WorldInit> setupWorldInitData(uint32_t num_worlds,
                                               EpisodeManager *episode_mgr,
                                               MapData *map_array)
{
    HeapArray<WorldInit> world_inits(num_worlds);
    for (uint32_t i = 0; i < num_worlds; i++) {
        world_inits[i] = WorldInit {
            episode_mgr,
            &map_array[i],
        };
    }
    return world_inits;
}

Manager::Impl * Manager::Impl::init(const Config &cfg)
{
    std::vector<MapData> cpu_maps =
        loadAllMaps(cfg.tracksDir, cfg.numWorlds);

    Sim::Config sim_cfg {
        .maxEpisodeLength = cfg.maxEpisodeLength,
        .targetLaps = cfg.targetLaps,
        .enableViewer = false,
        .coneRadius = cfg.coneRadius,
        .vehicleLength = cfg.vehicleLength,
        .vehicleWidth = cfg.vehicleWidth,
        .vehicleRearOverhang = cfg.vehicleRearOverhang,
    };

    switch (cfg.execMode) {
    case ExecMode::CPU: {
        EpisodeManager *episode_mgr = new EpisodeManager { 0 };

        auto *map_array = new MapData[cfg.numWorlds];
        memcpy(map_array, cpu_maps.data(), sizeof(MapData) * cfg.numWorlds);

        HeapArray<WorldInit> world_inits =
            setupWorldInitData(cfg.numWorlds, episode_mgr, map_array);

        return new CPUImpl(cfg, sim_cfg, episode_mgr, map_array,
                           world_inits.data());
    } break;

    case ExecMode::CUDA: {
#ifndef MADRONA_CUDA_SUPPORT
        FATAL("CUDA support not compiled in!");
#else
        CUcontext cu_ctx = MWCudaExecutor::initCUDA(cfg.gpuID);

        EpisodeManager *episode_mgr =
            (EpisodeManager *)cu::allocGPU(sizeof(EpisodeManager));
        REQ_CUDA(cudaMemset(episode_mgr, 0, sizeof(EpisodeManager)));

        auto *gpu_map_array =
            (MapData *)cu::allocGPU(sizeof(MapData) * cfg.numWorlds);
        REQ_CUDA(cudaMemcpy(gpu_map_array, cpu_maps.data(),
                            sizeof(MapData) * cfg.numWorlds,
                            cudaMemcpyHostToDevice));

        HeapArray<WorldInit> world_inits =
            setupWorldInitData(cfg.numWorlds, episode_mgr, gpu_map_array);

        return new GPUImpl(cu_ctx, cfg, sim_cfg, episode_mgr, gpu_map_array,
                           world_inits.data());
#endif
    } break;

    default: return nullptr;
    }
}

Manager::Manager(const Config &cfg)
    : impl_(Impl::init(cfg))
{}

Manager::~Manager() {}

void Manager::stepState()
{
    impl_->runTaskGraph((uint32_t)TaskGraphID::State);
}

void Manager::computeRewards()
{
    impl_->runTaskGraph((uint32_t)TaskGraphID::Reward);
}

void Manager::evaluateDones()
{
    impl_->runTaskGraph((uint32_t)TaskGraphID::DoneEval);
}

void Manager::applyReset()
{
    impl_->runTaskGraph((uint32_t)TaskGraphID::Reset);
}

void Manager::computeObservations()
{
    impl_->runTaskGraph((uint32_t)TaskGraphID::Observation);
}

Tensor Manager::resetTensor() const
{
    return impl_->exportTensor(ExportID::Reset, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::actionTensor() const
{
    return impl_->exportTensor(ExportID::Action, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 2});
}

Tensor Manager::positionTensor() const
{
    return impl_->exportTensor(ExportID::Position, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 2});
}

Tensor Manager::velocityTensor() const
{
    return impl_->exportTensor(ExportID::Velocity, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 2});
}

Tensor Manager::headingTensor() const
{
    return impl_->exportTensor(ExportID::Heading, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::egoObservationTensor() const
{
    return impl_->exportTensor(ExportID::EgoObservation, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 4});
}

Tensor Manager::frontConesObservationTensor() const
{
    return impl_->exportTensor(ExportID::FrontConesObservation,
                               TensorElementType::Float32,
                               {impl_->cfg.numWorlds, kObsFrontConeCount, 4});
}

Tensor Manager::centerlineObservationTensor() const
{
    return impl_->exportTensor(ExportID::CenterlineObservation,
                               TensorElementType::Float32,
                               {impl_->cfg.numWorlds, kObsCenterlinePoints, 2});
}

Tensor Manager::progressRewardTensor() const
{
    return impl_->exportTensor(ExportID::ProgressReward, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::velocityRewardTensor() const
{
    return impl_->exportTensor(ExportID::VelocityReward, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::boundaryPenaltyTensor() const
{
    return impl_->exportTensor(ExportID::BoundaryPenalty, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::actionDivergencePenaltyTensor() const
{
    return impl_->exportTensor(ExportID::ActionDivergencePenalty,
                               TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::actionMagnitudePenaltyTensor() const
{
    return impl_->exportTensor(ExportID::ActionMagnitudePenalty,
                               TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::coneCollisionPenaltyTensor() const
{
    return impl_->exportTensor(ExportID::ConeCollisionPenalty,
                               TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::finishRewardTensor() const
{
    return impl_->exportTensor(ExportID::FinishReward, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::stepLimitReachedTensor() const
{
    return impl_->exportTensor(ExportID::StepLimitReached, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::lapsCompleteTensor() const
{
    return impl_->exportTensor(ExportID::LapsComplete, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::outOfBoundsTensor() const
{
    return impl_->exportTensor(ExportID::OutOfBounds, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::doneTensor() const
{
    return impl_->exportTensor(ExportID::Done, TensorElementType::Float32,
                               {impl_->cfg.numWorlds, 1});
}

Tensor Manager::lapCountTensor() const
{
    return impl_->exportTensor(ExportID::LapCount, TensorElementType::Int32,
                               {impl_->cfg.numWorlds, 1});
}

}
