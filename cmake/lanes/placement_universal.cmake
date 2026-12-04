# SPDX-License-Identifier: AGPL-3.0-only
# Dynamic placement for the universal engine: N=1, TP=2..4 and DP=N decided from hw_profile.json data
# (measured per-card bandwidth, per-card VRAM, link matrix), plus the ratio-independent GDN / QSA / MLA head
# split in core/sharder. CPU only: the planner reads the profile, never a device node.
add_executable(test_dp_plan ${PROJECT_SOURCE_DIR}/tests/test_dp_plan.cpp)
target_include_directories(test_dp_plan PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_dp_plan PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_dp_plan PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_dp_plan COMMAND test_dp_plan)
set_tests_properties(test_dp_plan PROPERTIES TIMEOUT 120)

# tools/swarm_router.py owns the DP=N request path: longest-prefix affinity over the replicas, with an
# offline selftest so the matcher is exercised without a socket.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME swarm_router_selftest
         COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/swarm_router.py --selftest)
set_tests_properties(swarm_router_selftest PROPERTIES TIMEOUT 60)
