# SPDX-License-Identifier: AGPL-3.0-only
# VJ-205 real-model parity rig jobs (dense and routed MoE). The harness and its
# CPU test build everywhere; the drivers' device halves exist only in a
# VEGAJET_CPU_ONLY=OFF build, and they self-skip with exit 77 without /dev/kfd.
add_library(vj_ir_parity STATIC ir/parity.cpp)
target_include_directories(vj_ir_parity PUBLIC ${CMAKE_SOURCE_DIR})
target_compile_options(vj_ir_parity PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)

# CPU-side proof of the harness logic; also asserts both synthetic families lower
# and bind to schema-2 VM descriptors. No device, no model file.
add_executable(test_vj205_parity ir/tests/test_vj205_parity.cpp)
target_link_libraries(test_vj205_parity PRIVATE vj_ir_parity vj_ir_lower vj_ir_gpu_bind)
target_compile_options(test_vj205_parity PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
add_test(NAME vj205_parity_cpu COMMAND test_vj205_parity "${CMAKE_CURRENT_BINARY_DIR}/vj205-parity-fixtures")
set_tests_properties(vj205_parity_cpu PROPERTIES TIMEOUT 120)

foreach(family dense moe)
    string(TOUPPER ${family} FAMILY)
    add_executable(test_vj205_${family}_gpu ir/tests/vj205_gpu_driver.cpp)
    target_include_directories(test_vj205_${family}_gpu PRIVATE "${CMAKE_SOURCE_DIR}" "${CMAKE_SOURCE_DIR}/include")
    target_link_libraries(test_vj205_${family}_gpu PRIVATE vj_ir_parity vj_ir_lower vj_ir_gguf vj_ir_gpu_bind)
    target_compile_definitions(test_vj205_${family}_gpu PRIVATE VJ205_FAMILY_${FAMILY})
    target_compile_options(test_vj205_${family}_gpu PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
    # The device half (KFD runtime plus the schema-2 executor) exists only in a
    # device build, exactly like the other *_gpu tests: a CPU-only build keeps its
    # host half, which runs the arguments and the CPU reference and never claims a
    # GPU result.
    if(NOT VEGAJET_CPU_ONLY)
        target_compile_definitions(test_vj205_${family}_gpu PRIVATE VJ205_DEVICE)
        target_link_libraries(test_vj205_${family}_gpu PRIVATE vegajet_core Threads::Threads)
    endif()
endforeach()

# The written report must agree with the exit code: the driver once wrote the JSON before evaluate() set its
# top-level pass, so a passing job left "pass": false on disk (rig 2026-12-01). Host half, synthetic fixture.
add_test(NAME vj205_report_matches_exit
    COMMAND sh -c "\"$0\" --tokens 1,5,9 --report \"$1\" && python3 -c \"import json,sys; d=json.load(open(sys.argv[1])); assert d['pass'] is True and d['max_abs_limit'] is None and d['cosine_min_required'] == 0.9999, d\" \"$1\""
            $<TARGET_FILE:test_vj205_dense_gpu> "${CMAKE_CURRENT_BINARY_DIR}/vj205_report_matches_exit.json")
set_tests_properties(vj205_report_matches_exit PROPERTIES TIMEOUT 120)
