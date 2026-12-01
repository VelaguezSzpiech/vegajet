# SPDX-License-Identifier: AGPL-3.0-only
# VJ-110: source freeze is unconditional; staged CPU sidecars are all opt-in.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(_vj110_guard "${CMAKE_SOURCE_DIR}/tools/check_oracle_freeze.py")
add_custom_target(vj110_oracle_freeze
    COMMAND "${Python3_EXECUTABLE}" -B "${_vj110_guard}" --root "${CMAKE_SOURCE_DIR}"
    VERBATIM)
add_test(NAME vj110_oracle_freeze
    COMMAND "${Python3_EXECUTABLE}" -B "${_vj110_guard}" --root "${CMAKE_SOURCE_DIR}")
add_test(NAME vj110_oracle_freeze_contract
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/tests/test_oracle_freeze.py")
set_tests_properties(vj110_oracle_freeze vj110_oracle_freeze_contract
    PROPERTIES LABELS "vj110" TIMEOUT 30)
add_custom_target(vj110_sidecars DEPENDS vj110_oracle_freeze)

option(VEGAJET_VJ110_FP_ORACLES "Build staged CPU FP64/DFlash numerical references" OFF)
option(VEGAJET_VJ110_HOST_Q4 "Build staged CPU host-Q4 codec reference" OFF)
option(VEGAJET_VJ110_TREE_PLAN "Build staged CPU tree acceptance/commit reference" OFF)
option(VEGAJET_VJ110_RANK_TIMING "Build staged CPU rank timing aggregator" OFF)
option(VEGAJET_VJ110_DOT8 "Build staged CPU DOT8 universal/swizzle reference" OFF)

# Sidecars do not link into vegajet_core, the CLI, the model library or GPU modules.
function(vj110_library name)
    add_library(${name} STATIC ${ARGN})
    target_include_directories(${name} PUBLIC "${CMAKE_SOURCE_DIR}")
    target_compile_options(${name} PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
endfunction()
function(vj110_test name source library)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE ${library})
    target_compile_options(${name} PRIVATE ${VJ_WARN} -Werror -UNDEBUG -ffp-contract=off)
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES LABELS "vj110" TIMEOUT 60)
    add_dependencies(vj110_sidecars ${name})
endfunction()

if(VEGAJET_VJ110_FP_ORACLES)
    vj110_library(vj110_fp_reference core/fp_oracles.cpp core/dflash_step_ref.cpp)
    vj110_test(vj110_fp_oracles tests/test_fp_oracles.cpp vj110_fp_reference)
    vj110_test(vj110_dflash_step_ref tests/test_dflash_step_ref.cpp vj110_fp_reference)
    add_executable(vj110_dflash_hidden_diff tools/dflash_hidden_diff.cpp)
    target_link_libraries(vj110_dflash_hidden_diff PRIVATE vj110_fp_reference)
    target_compile_options(vj110_dflash_hidden_diff PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
    add_test(NAME vj110_dflash_hidden_diff COMMAND vj110_dflash_hidden_diff --self-test)
    set_tests_properties(vj110_dflash_hidden_diff PROPERTIES LABELS "vj110" TIMEOUT 60)
    add_dependencies(vj110_sidecars vj110_dflash_hidden_diff)
endif()
if(VEGAJET_VJ110_HOST_Q4)
    vj110_library(vj110_host_q4_reference core/host_q4.cpp)
    vj110_test(vj110_host_q4 tests/test_host_q4.cpp vj110_host_q4_reference)
endif()
if(VEGAJET_VJ110_TREE_PLAN)
    vj110_library(vj110_tree_reference core/spec_tree.cpp core/spec_engine.cpp)
    vj110_test(vj110_spec_tree tests/test_spec_tree.cpp vj110_tree_reference)
endif()
if(VEGAJET_VJ110_RANK_TIMING)
    vj110_library(vj110_rank_reference core/rank_timing.cpp)
    vj110_test(vj110_rank_timing tests/test_rank_timing.cpp vj110_rank_reference)
endif()
if(VEGAJET_VJ110_DOT8)
    vj110_library(vj110_dot8_reference core/staged_dot8.cpp core/q4_dot8_repack.cpp
        core/quant_repacker.cpp)
    vj110_test(vj110_dot8_universal tests/test_v13_dot8_universal.cpp vj110_dot8_reference)
endif()
