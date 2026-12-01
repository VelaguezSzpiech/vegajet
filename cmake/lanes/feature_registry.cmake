# Lane: infra/structural-speedups -- shared feature/backend registry and planner VRAM headroom.
# Registered here instead of the top-level CMakeLists.txt (lane rule).
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/feature_registry.cpp
                                    ${PROJECT_SOURCE_DIR}/core/runtime_adapter.cpp)
# Contract headers (include/vegajet/*.hpp) are included as "vegajet/<name>.hpp".
target_include_directories(vegajet_core PUBLIC ${PROJECT_SOURCE_DIR}/include)

vj_test(test_planner_headroom)
target_link_libraries(test_planner_headroom PRIVATE vj_planner)
vj_test(test_feature_registry)
vj_test(test_runtime_adapter)

# Concrete RuntimeAdapter implementations for VJ-201, VJ-304, VJ-306, VJ-309, VJ-400, VJ-401, VJ-402
# (lane/runtime/wire-features b3a26ab; moved here from the top-level CMakeLists.txt).
target_sources(vegajet_core PRIVATE
    ${PROJECT_SOURCE_DIR}/core/autopack/cache.cpp
    ${PROJECT_SOURCE_DIR}/core/autopack/placement.cpp
    ${PROJECT_SOURCE_DIR}/core/hot_promoter.cpp
    ${PROJECT_SOURCE_DIR}/core/promoter_stage.cpp
    ${PROJECT_SOURCE_DIR}/backends/vulkan/vk_device_select.cpp
    ${PROJECT_SOURCE_DIR}/core/capacity_plan.cpp
    ${PROJECT_SOURCE_DIR}/core/row_source.cpp
    ${PROJECT_SOURCE_DIR}/core/weight_loader.cpp
    ${PROJECT_SOURCE_DIR}/core/load_upload.cpp
    ${PROJECT_SOURCE_DIR}/core/offload/ddr_backend.cpp
    ${PROJECT_SOURCE_DIR}/core/transport/tcp_transport.cpp
    ${PROJECT_SOURCE_DIR}/core/transport/verbs.cpp
    ${PROJECT_SOURCE_DIR}/core/transport/roce_transport.cpp
    ${PROJECT_SOURCE_DIR}/core/kv_ship.cpp
)
set_source_files_properties(${PROJECT_SOURCE_DIR}/core/offload/ddr_backend.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_link_libraries(vegajet_core PUBLIC vj_planner)
