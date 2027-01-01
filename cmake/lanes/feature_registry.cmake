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

# With the VJ-309 lane, core/feature_registry.cpp probes this machine's Vulkan loader behind
# VEGAJET_VULKAN_DETECT, and so does test_vk_device_select's configuration; wire both into the
# same definitions so the registry reports what `vegajet vk-smoke` would run. Keyed on the option, not
# on TARGET vj_vk_kernels: the lane files are included in glob order, so that target does not exist
# yet when this file is read.
if(VEGAJET_VULKAN)
    # detect_vulkan() (feature_registry.cpp) and the VJ-309 adapter (runtime_adapter.cpp) live in vegajet_core and
    # call vj::vk::Backend / shaders_embedded(), so every binary that links vegajet_core needs the Vulkan objects,
    # not only test_feature_registry (test_serve_cli and others failed to link with -DVEGAJET_VULKAN=ON).
    target_link_libraries(vegajet_core PUBLIC vj_vk_kernels vj_ir)
    # core/feature_registry.cpp reaches vj::vk::Backend through detect_vulkan() only when its own
    # compilation sees VEGAJET_VULKAN_DETECT, so the definition must reach vegajet_core too.
    target_compile_definitions(vegajet_core PUBLIC VEGAJET_VULKAN_DETECT=1)
    # ... and VEGAJET_VULKAN, which the source tests with #if: a 0 from a target (rather than an
    # undefined macro) keeps -Wundef-style checks quiet in every lane that reads it.
    target_compile_definitions(vegajet_core PUBLIC VEGAJET_VULKAN=1)
else()
    target_compile_definitions(vegajet_core PUBLIC VEGAJET_VULKAN=0)
endif()
if(Python3_FOUND)
    add_test(NAME test_engine_catalog_hashes COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_engine_catalog_hashes.py")
    # Argument validation for `vk-smoke` / `--backend vulkan --op`; device-independent.
    add_test(NAME feature_registry_cli COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vk_cli_args.py" "$<TARGET_FILE:vegajet>")
    set_tests_properties(feature_registry_cli PROPERTIES TIMEOUT 600)
endif()
