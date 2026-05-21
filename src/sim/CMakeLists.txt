set(SIMULATOR_SRCS
    types.hpp map/map.hpp sim.hpp sim.cpp
    kinematics/bicycle_model.hpp
    state/types.hpp
    state/movement.hpp
    state/out_of_bounds.hpp
    state/aggregator.hpp
    rewards/types.hpp
    rewards/progress.hpp
    rewards/boundary.hpp
    rewards/cone_collision.hpp
    rewards/finish.hpp
    rewards/aggregate.hpp
    dones/lap_progress.hpp
    dones/types.hpp
    dones/step_limit.hpp
    dones/sync.hpp
    dones/apply_reset.hpp
    taskgraph_ids.hpp
    utils/top_k_smallest.hpp
    utils/centerline_arc.hpp
    utils/point_in_polygon.hpp
    utils/circle_obbox.hpp
    observations/types.hpp
    observations/ego.hpp
    observations/front_cones.hpp
    observations/aggregator.hpp
    map/aggregator.hpp
    rewards/aggregator.hpp
    dones/aggregator.hpp
    pipeline/core.hpp
    pipeline/world_init.hpp
    pipeline/aggregator.hpp
)

set(MANAGER_SRCS
    mgr.hpp mgr.cpp
    track_loader.hpp
)

add_library(madrona_simple_ex_cpu_impl STATIC
    ${SIMULATOR_SRCS}
)

# So headers under subfolders (map/, rewards/, …) can `#include "types.hpp"`.
target_include_directories(madrona_simple_ex_cpu_impl PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(madrona_simple_ex_cpu_impl
    PUBLIC
        madrona_mw_core
    PRIVATE
        madrona_common
)

add_library(madrona_simple_ex_mgr SHARED
    ${MANAGER_SRCS}
)

target_include_directories(madrona_simple_ex_mgr PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(madrona_simple_ex_mgr PRIVATE
    madrona_python_utils
    madrona_common
    madrona_importer
    madrona_json
    madrona_mw_cpu
    madrona_simple_ex_cpu_impl
)

if (TARGET madrona_mw_gpu)
    # Must match ``mgr.cpp`` (ExecMode::CUDA) and the Python module: link-interface
    # defs do not always reach ``mgr.cpp``; force the same macro the GPU stack uses.
    target_compile_definitions(madrona_simple_ex_mgr PRIVATE
        MADRONA_CUDA_SUPPORT=1
    )

    madrona_build_compile_defns(
        OUT_TARGET
            madrona_simple_ex_gpu_srcs
        SOURCES_DEFN
            SIMPLE_SRC_LIST
        FLAGS_DEFN
            SIMPLE_COMPILE_FLAGS 
        SRCS
            ${SIMULATOR_SRCS}
    )

    target_link_libraries(madrona_simple_ex_mgr PRIVATE
        madrona_simple_ex_gpu_srcs
        madrona_mw_gpu
    )
endif()

target_compile_definitions(madrona_simple_ex_mgr PRIVATE
    -DDATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../data/"
)

madrona_python_module(_madrona_fsae_tracks_cpp
    bindings.cpp
)

target_include_directories(_madrona_fsae_tracks_cpp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(_madrona_fsae_tracks_cpp PRIVATE
    madrona_hdrs
    madrona_simple_ex_mgr
)

# Match Manager GPU path: bindings expose ``cuda_sim_supported`` when MWGPU is linked.
if (TARGET madrona_mw_gpu)
    target_compile_definitions(_madrona_fsae_tracks_cpp PRIVATE
        MADRONA_CUDA_SUPPORT=1
    )
endif()
