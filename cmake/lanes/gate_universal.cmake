# SPDX-License-Identifier: AGPL-3.0-only
# Universal engine integration gates (worker 6): the IR lowering and its refusal path, the three-card
# TP/DP placement plans with the shared host Engram, the speculative rollback + governor contract, and
# the offline gate script. CPU only: no device node is opened and no code object is ever executed.

add_executable(test_universal_ir
    ${PROJECT_SOURCE_DIR}/tests/test_universal_ir.cpp
    ${PROJECT_SOURCE_DIR}/ops/universal_support.cpp)
target_include_directories(test_universal_ir PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_universal_ir PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_universal_ir PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_universal_ir COMMAND test_universal_ir)
set_tests_properties(test_universal_ir PROPERTIES TIMEOUT 120)

add_executable(test_dp_swarm_plan ${PROJECT_SOURCE_DIR}/tests/test_dp_swarm_plan.cpp)
target_include_directories(test_dp_swarm_plan PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_dp_swarm_plan PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_dp_swarm_plan PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_dp_swarm_plan COMMAND test_dp_swarm_plan)
set_tests_properties(test_dp_swarm_plan PROPERTIES TIMEOUT 120)

add_executable(test_universal_spec ${PROJECT_SOURCE_DIR}/tests/test_universal_spec.cpp)
target_include_directories(test_universal_spec PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
# vj_suffix owns core/suffix_governor.cpp (the AcceptanceGovernor contract this test exercises), so it must
# be linked as well as vegajet_core; a forward reference is fine, CMake resolves target names at generate
# time even though suffix.cmake is processed after this file.
target_link_libraries(test_universal_spec PRIVATE vegajet_core vj_suffix Threads::Threads)
target_compile_options(test_universal_spec PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_universal_spec COMMAND test_universal_spec)
set_tests_properties(test_universal_spec PROPERTIES TIMEOUT 120)

# The unified executor both front ends go through: GGUF metadata -> blueprint Description -> ops::ModelDesc
# -> role classification -> the support gate. CPU-compilable, opens no device node, so the admissibility
# check is testable without a GPU.
# Both translation units belong to vegajet_models: the executor calls blueprint::describe/lower, which live
# there, and choose_formats is its own gate rather than part of vegajet_core. Putting them here (not in
# vegajet_core) keeps the dependency direction right.
target_sources(vegajet_models PRIVATE
    ${PROJECT_SOURCE_DIR}/core/universal_executor.cpp
    ${PROJECT_SOURCE_DIR}/ops/universal_support.cpp)
add_executable(test_universal_executor ${PROJECT_SOURCE_DIR}/tests/test_universal_executor.cpp)
target_include_directories(test_universal_executor PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_universal_executor PRIVATE vegajet_models Threads::Threads)
target_compile_options(test_universal_executor PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_universal_executor COMMAND test_universal_executor)
set_tests_properties(test_universal_executor PROPERTIES TIMEOUT 120)

# Speculative-drafting policy, both halves: the header decision and the scheduler honouring a per-request
# opt-out while a neighbour in the same step still drafts.
add_executable(test_server_spec_policy ${PROJECT_SOURCE_DIR}/tests/test_server_spec_policy.cpp)
target_include_directories(test_server_spec_policy PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_server_spec_policy PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_server_spec_policy PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_server_spec_policy COMMAND test_server_spec_policy)
set_tests_properties(test_server_spec_policy PROPERTIES TIMEOUT 120)

# The offline gate script: the self-test half runs here (synthetic fixtures, no hardware). Its isa,
# telemetry, UMC and parity halves need real code objects or run logs, so they are invoked by hand
# with --hsaco / --isa-dir / --log and are not part of ctest.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME vj_universal_gate_selftest COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tools/vj_universal_gate.py --selftest)
set_tests_properties(vj_universal_gate_selftest PROPERTIES TIMEOUT 120
    ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")

# Greedy token parity against llama.cpp goldens (strict, or the owner's Hy4-only near-tie margin rule).
add_test(NAME vj_greedy_parity_selftest COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tools/greedy_parity.py --selftest)
set_tests_properties(vj_greedy_parity_selftest PROPERTIES TIMEOUT 60
    ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
