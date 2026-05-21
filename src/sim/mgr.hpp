#pragma once
#ifdef gridworld_madrona_mgr_EXPORTS
#define MGR_EXPORT MADRONA_EXPORT
#else
#define MGR_EXPORT MADRONA_IMPORT
#endif

#include <memory>
#include <string>

#include <madrona/py/utils.hpp>
#include <madrona/exec_mode.hpp>

#include "taskgraph_ids.hpp"

namespace madsimple {

class Manager {
public:
    struct Config {
        std::string tracksDir;
        uint32_t maxEpisodeLength;
        uint32_t targetLaps;
        madrona::ExecMode execMode;
        uint32_t numWorlds;
        int gpuID;
        float coneRadius;
        float vehicleLength;
        float vehicleWidth;
        float vehicleRearOverhang;
    };

    MGR_EXPORT Manager(const Config &cfg);
    MGR_EXPORT ~Manager();

    MGR_EXPORT void stepState();
    MGR_EXPORT void computeRewards();
    MGR_EXPORT void evaluateDones();
    MGR_EXPORT void applyReset();
    MGR_EXPORT void computeObservations();

    MGR_EXPORT madrona::py::Tensor resetTensor() const;
    MGR_EXPORT madrona::py::Tensor actionTensor() const;
    MGR_EXPORT madrona::py::Tensor positionTensor() const;
    MGR_EXPORT madrona::py::Tensor velocityTensor() const;
    MGR_EXPORT madrona::py::Tensor headingTensor() const;
    MGR_EXPORT madrona::py::Tensor egoObservationTensor() const;
    MGR_EXPORT madrona::py::Tensor frontConesObservationTensor() const;
    MGR_EXPORT madrona::py::Tensor centerlineObservationTensor() const;
    MGR_EXPORT madrona::py::Tensor progressRewardTensor() const;
    MGR_EXPORT madrona::py::Tensor velocityRewardTensor() const;
    MGR_EXPORT madrona::py::Tensor boundaryPenaltyTensor() const;
    MGR_EXPORT madrona::py::Tensor actionDivergencePenaltyTensor() const;
    MGR_EXPORT madrona::py::Tensor actionMagnitudePenaltyTensor() const;
    MGR_EXPORT madrona::py::Tensor coneCollisionPenaltyTensor() const;
    MGR_EXPORT madrona::py::Tensor finishRewardTensor() const;
    MGR_EXPORT madrona::py::Tensor stepLimitReachedTensor() const;
    MGR_EXPORT madrona::py::Tensor lapsCompleteTensor() const;
    MGR_EXPORT madrona::py::Tensor outOfBoundsTensor() const;
    MGR_EXPORT madrona::py::Tensor doneTensor() const;
    MGR_EXPORT madrona::py::Tensor lapCountTensor() const;

private:
    struct Impl;
    struct CPUImpl;
    struct GPUImpl;

    std::unique_ptr<Impl> impl_;
};

}
