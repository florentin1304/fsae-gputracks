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

namespace madsimple {

class Manager {
public:
    struct Config {
        // Path to the tracks directory (contains track_000000/, track_000001/, …)
        std::string tracksDir;
        uint32_t maxEpisodeLength;
        uint32_t targetLaps;
        madrona::ExecMode execMode;
        uint32_t numWorlds;
        int gpuID;
    };

    // Tracks are loaded automatically from tracksDir; world i uses
    // track_{i % num_available_tracks}/track.json.
    MGR_EXPORT Manager(const Config &cfg);
    MGR_EXPORT ~Manager();

    MGR_EXPORT void step();

    MGR_EXPORT madrona::py::Tensor resetTensor() const;
    MGR_EXPORT madrona::py::Tensor actionTensor() const;     // [W, 2]  float32
    MGR_EXPORT madrona::py::Tensor positionTensor() const;   // [W, 2]  float32
    MGR_EXPORT madrona::py::Tensor velocityTensor() const;   // [W, 2]  float32
    MGR_EXPORT madrona::py::Tensor headingTensor() const;    // [W, 1]  float32
    // [W, 4]  speed, acceleration, steering, yaw_rate
    MGR_EXPORT madrona::py::Tensor egoObservationTensor() const;
    // [W, 10, 4]  per cone: forward, lateral, distance, side (-1 left, +1 right)
    MGR_EXPORT madrona::py::Tensor frontConesObservationTensor() const;
    // [W, 50, 2]  next 50 centerline points in ego frame: forward, lateral
    MGR_EXPORT madrona::py::Tensor centerlineObservationTensor() const;
    MGR_EXPORT madrona::py::Tensor progressRewardTensor() const;          // [W, 1]
    MGR_EXPORT madrona::py::Tensor boundaryPenaltyTensor() const;       // [W, 1]
    MGR_EXPORT madrona::py::Tensor actionDivergencePenaltyTensor() const; // [W, 1]
    MGR_EXPORT madrona::py::Tensor doneTensor() const;       // [W, 1]  float32
    MGR_EXPORT madrona::py::Tensor lapCountTensor() const;   // [W, 1]  uint32

private:
    struct Impl;
    struct CPUImpl;
    struct GPUImpl;

    std::unique_ptr<Impl> impl_;
};

}
