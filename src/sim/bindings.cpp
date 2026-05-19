#include "mgr.hpp"

#include <madrona/macros.hpp>
#include <madrona/py/bindings.hpp>

namespace nb = nanobind;

namespace madsimple {

NB_MODULE(_madrona_fsae_tracks_cpp, m) {
    madrona::py::setupMadronaSubmodule(m);

#ifdef MADRONA_CUDA_SUPPORT
    m.attr("cuda_sim_supported") = true;
#else
    m.attr("cuda_sim_supported") = false;
#endif

    nb::class_<Manager>(m, "RacingSimulator")
        .def("__init__", [](Manager *self,
                            const char *tracks_dir,
                            int64_t max_episode_length,
                            int64_t target_laps,
                            madrona::py::PyExecMode exec_mode,
                            int64_t num_worlds,
                            int64_t gpu_id) {
            new (self) Manager(Manager::Config {
                .tracksDir = tracks_dir,
                .maxEpisodeLength = (uint32_t)max_episode_length,
                .targetLaps = (uint32_t)target_laps,
                .execMode = exec_mode,
                .numWorlds = (uint32_t)num_worlds,
                .gpuID = (int)gpu_id,
            });
        },
           nb::arg("tracks_dir"),
           nb::arg("max_episode_length"),
           nb::arg("target_laps") = 2,
           nb::arg("exec_mode"),
           nb::arg("num_worlds"),
           nb::arg("gpu_id") = -1)
        .def("step_state", &Manager::stepState)
        .def("compute_rewards", &Manager::computeRewards)
        .def("evaluate_dones", &Manager::evaluateDones)
        .def("apply_reset", &Manager::applyReset)
        .def("compute_observations", &Manager::computeObservations)
        .def("reset_tensor", &Manager::resetTensor)
        .def("action_tensor", &Manager::actionTensor)
        .def("position_tensor", &Manager::positionTensor)
        .def("velocity_tensor", &Manager::velocityTensor)
        .def("heading_tensor", &Manager::headingTensor)
        .def("ego_observation_tensor", &Manager::egoObservationTensor)
        .def("front_cones_observation_tensor",
             &Manager::frontConesObservationTensor)
        .def("centerline_observation_tensor",
             &Manager::centerlineObservationTensor)
        .def("progress_reward_tensor", &Manager::progressRewardTensor)
        .def("boundary_penalty_tensor", &Manager::boundaryPenaltyTensor)
        .def("action_divergence_penalty_tensor",
             &Manager::actionDivergencePenaltyTensor)
        .def("step_limit_reached_tensor", &Manager::stepLimitReachedTensor)
        .def("laps_complete_tensor", &Manager::lapsCompleteTensor)
        .def("out_of_bounds_tensor", &Manager::outOfBoundsTensor)
        .def("done_tensor", &Manager::doneTensor)
        .def("lap_count_tensor", &Manager::lapCountTensor)
    ;
}

}
