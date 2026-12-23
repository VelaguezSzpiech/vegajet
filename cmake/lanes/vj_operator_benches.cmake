# SPDX-License-Identifier: AGPL-3.0-only
add_executable(test_bench_op_common tests/test_bench_op_common.cpp)
target_include_directories(test_bench_op_common PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_bench_op_common PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_bench_op_common COMMAND test_bench_op_common)

add_executable(bench_op_ling tests/bench_op_ling.cpp)
target_link_libraries(bench_op_ling PRIVATE vegajet_core Threads::Threads)
target_include_directories(bench_op_ling PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(bench_op_ling PRIVATE ${VJ_WARN})

if(NOT VEGAJET_CPU_ONLY)
    function(vj_operator_bench name)
        set(target bench_op_${name})
        add_executable(${target} tests/${target}.cpp)
        target_link_libraries(${target} PRIVATE vegajet_core Threads::Threads)
        target_compile_options(${target} PRIVATE ${VJ_WARN})
        add_dependencies(${target} hsaco_vj_kfd_base ${ARGN})
    endfunction()
    vj_operator_bench(gemv hsaco_vj_quant_ops hsaco_vj_sub4_dot8_gemv)
    vj_operator_bench(router_topk hsaco_vj_quant_ops hsaco_vj_vm_batch_ops)
    vj_operator_bench(hc_epilogue hsaco_vj_universal_vm hsaco_vj_ornith_ar)
    vj_operator_bench(ar_bar0 hsaco_vj_universal_vm)
    vj_operator_bench(moe_iq hsaco_vj_vm_moe_iq)
    vj_operator_bench(latent_attn hsaco_vj_universal_vm)
    target_compile_options(bench_op_moe_iq PRIVATE -ffp-contract=off)  # the host oracle replays exact fmaf/add order
    target_compile_options(bench_op_latent_attn PRIVATE -ffp-contract=off)
    vj_operator_bench(vm_ops hsaco_vj_universal_vm)
    # Rig calibration (P2P write bandwidth over the peer-BAR path), not a judged operator.
    add_executable(bench_p2p_bw tests/bench_p2p_bw.cpp)
    target_link_libraries(bench_p2p_bw PRIVATE vegajet_core Threads::Threads)
    target_compile_options(bench_p2p_bw PRIVATE ${VJ_WARN})
    add_dependencies(bench_p2p_bw hsaco_vj_kfd_base)
    target_sources(bench_op_vm_ops PRIVATE ${PROJECT_SOURCE_DIR}/core/vm_interp.cpp
                   ${PROJECT_SOURCE_DIR}/core/vm_interp_qwen4exp.cpp ${PROJECT_SOURCE_DIR}/core/vm_interp_hy4.cpp)
    target_include_directories(bench_op_vm_ops PRIVATE ${PROJECT_SOURCE_DIR})
    target_compile_options(bench_op_vm_ops PRIVATE -ffp-contract=off)
endif()

# Rung 1 silicon probe: Q2 2.25-bpw dp4a streamer vs the sealed G1 T3 streamer.
# --cpu-test runs offline in every build; the silicon modes require an exclusive gpuq TP3 lease.
add_executable(bench_q2_streamer tests/bench_q2_streamer.cpp)
target_link_libraries(bench_q2_streamer PRIVATE vegajet_core Threads::Threads)
target_include_directories(bench_q2_streamer PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(bench_q2_streamer PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_q2_streamer_cpu COMMAND bench_q2_streamer --cpu-test)
if(NOT VEGAJET_CPU_ONLY)
    add_dependencies(bench_q2_streamer hsaco_vj_kfd_base hsaco_vj_ds41_q2_dp4a_streamer hsaco_vj_moonshot_g1_streamer)
endif()

# Production Q2 routed FFN: offline oracles (--cpu-test, --fixture) and the gpuq-gated silicon parity probe.
add_executable(bench_q2_ffn tests/bench_q2_ffn.cpp)
target_link_libraries(bench_q2_ffn PRIVATE vegajet_core vegajet_models Threads::Threads)
target_include_directories(bench_q2_ffn PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(bench_q2_ffn PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_q2_ffn_cpu COMMAND bench_q2_ffn --cpu-test)
set_tests_properties(test_q2_ffn_cpu PROPERTIES TIMEOUT 900)
if(NOT VEGAJET_CPU_ONLY)
    add_dependencies(bench_q2_ffn hsaco_vj_kfd_base hsaco_vj_ds41_q2_gu hsaco_vj_ds41_q2_down)
endif()

# Dense trunk v2 kernels (sol_csa_v2, fitq_shared_gu_v2, sol_dual_v2): CPU oracles and silicon A/B microbenchmark.
add_executable(bench_dense_trunk tests/bench_dense_trunk.cpp)
target_link_libraries(bench_dense_trunk PRIVATE vegajet_core vegajet_models Threads::Threads)
target_include_directories(bench_dense_trunk PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(bench_dense_trunk PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_dense_trunk_abi_cpu COMMAND bench_dense_trunk --cpu-test)
if(NOT VEGAJET_CPU_ONLY)
    add_dependencies(bench_dense_trunk hsaco_vj_kfd_base
        hsaco_vj_ds41_sol_csa hsaco_vj_ds41_sol_csa_v2
        hsaco_vj_ds41_fitq_shared hsaco_vj_ds41_fitq_shared_gu_v2
        hsaco_vj_ds41_sol_dual hsaco_vj_ds41_sol_dual_v2)
endif()
foreach(_dt_test IN ITEMS test_ds41_sol_csa_v2_cpu test_ds41_shared_gu_v2_cpu test_ds41_sol_dual_v2_cpu)
    add_executable(${_dt_test} tests/${_dt_test}.cpp)
    target_include_directories(${_dt_test} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(${_dt_test} PRIVATE ${VJ_WARN} -ffp-contract=off)
    add_test(NAME ${_dt_test} COMMAND ${_dt_test})
endforeach()
# Offline overlay builder: GIGA FITQ pack (read-only) -> VJQ2OVL1 overlay of VJ_Q2G64 bank images.
add_executable(vj_q2_overlay tools/vj_q2_overlay.cpp)
target_link_libraries(vj_q2_overlay PRIVATE vegajet_core vegajet_models Threads::Threads)
target_include_directories(vj_q2_overlay PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(vj_q2_overlay PRIVATE ${VJ_WARN})

# Rung 1/2a offline guards (CPU only): dynk lockstep with the stock kernels, the T3 -> Q2 repack
# tool (bit-exact against bench_q2_streamer --oracle when built) and the new objects' budgets.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME test_ds41_fitq_dynk_lockstep
             COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ds41_fitq_dynk_lockstep.py")
    add_test(NAME test_repack_t3_to_q2
             COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_repack_t3_to_q2.py")
    add_test(NAME test_q2_ffn_fixture
             COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_q2_ffn_fixture.py")
    set_tests_properties(test_q2_ffn_fixture PROPERTIES ENVIRONMENT "VJ_BUILD_DIR=${CMAKE_BINARY_DIR}" TIMEOUT 900)
    set_tests_properties(test_repack_t3_to_q2 PROPERTIES ENVIRONMENT "VJ_BUILD_DIR=${CMAKE_BINARY_DIR}")
    if(NOT VEGAJET_CPU_ONLY)
        add_test(NAME test_rung12_objects
                 COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rung12_objects.py")
        set_tests_properties(test_rung12_objects PROPERTIES ENVIRONMENT "VJ_HSACO_DIR=${CMAKE_BINARY_DIR}/hsaco")
    endif()
endif()
