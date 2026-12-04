# SPDX-License-Identifier: AGPL-3.0-only
# Worker 5: the unified speculative draft contract (CPU only). core/spec_engine, core/spec_cascade,
# core/mtp_draft and core/dflash_host already build into vegajet_core; this lane adds the acceptance
# governor (core/spec_gate.cpp, header-only Gate stays where models link it) and the contract test.
add_library(vj_spec_universal STATIC
    ${PROJECT_SOURCE_DIR}/core/spec_gate.cpp)
target_include_directories(vj_spec_universal PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(vj_spec_universal PUBLIC cxx_std_17)
target_link_libraries(vj_spec_universal PUBLIC vegajet_core)
target_compile_options(vj_spec_universal PRIVATE ${VJ_WARN})

# One versioned drafter descriptor per kind, the M = K + 1 verification transaction with exact FP32 ring and
# KV rollback, the acceptance governor (auto-disable, forced off at a continuous batch of 3) and the
# >= 4-token suffix short-circuit.
add_executable(test_spec_unified ${PROJECT_SOURCE_DIR}/tests/test_spec_unified.cpp)
target_link_libraries(test_spec_unified PRIVATE vj_spec_universal vegajet_core Threads::Threads)
target_compile_options(test_spec_unified PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_spec_unified COMMAND test_spec_unified)
set_tests_properties(test_spec_unified PROPERTIES TIMEOUT 120)
