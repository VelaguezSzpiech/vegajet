# SPDX-License-Identifier: AGPL-3.0-only
# Lane: vj311 (pipeline-parallel transport: 64 B frame codec over TCP sockets and an in-memory
# loopback that runs the same wire model, plus the stage scheduler and the IR stage pipeline).
# CPU only: no GPU, no ROCm.
add_library(vj_pp STATIC
    ${PROJECT_SOURCE_DIR}/core/transport/tcp_transport.cpp
    ${PROJECT_SOURCE_DIR}/core/pp/pipeline.cpp
    ${PROJECT_SOURCE_DIR}/core/pp/stage_graph.cpp
    ${PROJECT_SOURCE_DIR}/core/pp/ir_stage.cpp
    ${PROJECT_SOURCE_DIR}/core/sharder.cpp)
target_include_directories(vj_pp PUBLIC ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_compile_features(vj_pp PUBLIC cxx_std_17)
target_compile_options(vj_pp PRIVATE ${VJ_WARN})
target_link_libraries(vj_pp PUBLIC vj_ir Threads::Threads)

add_executable(vj_pp_transport_test ${PROJECT_SOURCE_DIR}/tests/test_pp_transport.cpp)
target_link_libraries(vj_pp_transport_test PRIVATE vj_pp)
target_compile_options(vj_pp_transport_test PRIVATE ${VJ_WARN})
add_test(NAME test_pp_transport COMMAND vj_pp_transport_test)

add_executable(vj_pp_pipeline_test ${PROJECT_SOURCE_DIR}/tests/test_pp_pipeline.cpp)
target_link_libraries(vj_pp_pipeline_test PRIVATE vj_pp)
target_compile_options(vj_pp_pipeline_test PRIVATE ${VJ_WARN})
add_test(NAME test_pp_pipeline COMMAND vj_pp_pipeline_test)

# C311-5/C311-6: split IR graph -> per-stage interpret() over pp::Link, bit-exact vs one graph.
add_executable(vj_pp_stage_test ${PROJECT_SOURCE_DIR}/tests/test_pp_stage.cpp)
target_link_libraries(vj_pp_stage_test PRIVATE vj_pp vj_ir_lower)
target_compile_options(vj_pp_stage_test PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_pp_stage COMMAND vj_pp_stage_test)

add_executable(vj_pp_stage ${PROJECT_SOURCE_DIR}/cli/pp_stage.cpp)
target_link_libraries(vj_pp_stage PRIVATE vj_pp vj_ir_lower)
target_compile_options(vj_pp_stage PRIVATE ${VJ_WARN} -ffp-contract=off)

set_tests_properties(test_pp_transport test_pp_pipeline test_pp_stage PROPERTIES TIMEOUT 300)
