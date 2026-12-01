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
