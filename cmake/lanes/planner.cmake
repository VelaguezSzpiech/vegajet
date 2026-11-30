# SPDX-License-Identifier: AGPL-3.0-only
# Deliberately independent of vegajet_core / vegajet_models and all GPU targets.
add_library(vj_planner STATIC
    ${PROJECT_SOURCE_DIR}/planner/planner.cpp
    ${PROJECT_SOURCE_DIR}/planner/catalog.cpp
    ${PROJECT_SOURCE_DIR}/core/sharder.cpp)
target_include_directories(vj_planner PUBLIC ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR})
target_compile_features(vj_planner PUBLIC cxx_std_17)
target_compile_options(vj_planner PRIVATE -Wall -Wextra -Wpedantic)

add_executable(vj_planner_test ${PROJECT_SOURCE_DIR}/tests/planner_test.cpp)
target_link_libraries(vj_planner_test PRIVATE vj_planner)
add_test(NAME planner_unit COMMAND vj_planner_test)
add_executable(vj_planner_probe ${PROJECT_SOURCE_DIR}/tests/planner_probe.cpp)
target_link_libraries(vj_planner_probe PRIVATE vj_planner)
# Each public contract must compile alone (not just through incidental includes).
foreach(header error planner autopack autocut ir transport)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/planner_contract_${header}.cpp")
    file(GENERATE OUTPUT "${source}" CONTENT "#include <vegajet/${header}.hpp>
")
    target_sources(vj_planner_test PRIVATE "${source}")
endforeach()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME planner_python_parity COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/planner_fixtures.py --probe $<TARGET_FILE:vj_planner_probe>)
set_tests_properties(planner_unit planner_python_parity PROPERTIES TIMEOUT 60)
