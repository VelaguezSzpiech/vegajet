# SPDX-License-Identifier: AGPL-3.0-only
# Lane: vj219 (auto serve/bench defaults, `vegajet bench --report/--compare`, VJ-E catalogue in CLI messages).
# CPU only: estimated hardware profiles and synthetic scorecards, no device nodes.
target_sources(vegajet_core PRIVATE
    ${PROJECT_SOURCE_DIR}/core/auto_defaults.cpp
    ${PROJECT_SOURCE_DIR}/core/error_catalog.cpp)
target_include_directories(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_include_directories(vegajet_cli PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(vegajet_cli PRIVATE vj_planner vj_gpu_family)

vj_test(test_auto_defaults)
target_link_libraries(test_auto_defaults PRIVATE vegajet_core vj_planner vj_gpu_family)

# cmake/lanes/vj201.cmake compiles cli/reference_plan.cpp into its placement test; that translation unit
# now calls the auto-default picker, so the test needs the same core objects as the CLI.
if(TARGET test_autopack_placement)
  target_link_libraries(test_autopack_placement PRIVATE vegajet_core vj_gpu_family)
endif()
vj_test(test_bench_compare)

if(Python3_FOUND)
  add_test(NAME test_error_catalog
           COMMAND Python3::Interpreter -B -m unittest discover
                   -s tests/python -p "test_error_catalog*.py" -v
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
else()
  message(STATUS "Python3 interpreter not found: VJ-219 error catalogue test is not registered")
endif()
