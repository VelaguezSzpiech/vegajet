# SPDX-License-Identifier: AGPL-3.0-only
# Offline QA: CPU-only reference oracles over the real GGUF headers.
#
# tests/offline_qa_manifest.hpp rebuilds tests/fixtures/gguf_headers/<model>.manifest as a SPARSE GGUF of the real
# logical size (header bytes + an ftruncate hole), so these run at real scale with no multi-GB file, no device node,
# no /sys path and no network -- the same shape tests/test_universal_e2e.cpp uses for the header checks, extended to
# the TP=3 split arithmetic and to the per-family math each architecture depends on.

add_executable(test_offline_ref_qwen4_tp3 ${PROJECT_SOURCE_DIR}/tests/test_offline_ref_qwen4_tp3.cpp)
target_include_directories(test_offline_ref_qwen4_tp3 PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_offline_ref_qwen4_tp3 PRIVATE vegajet_models vegajet_core Threads::Threads)
target_compile_options(test_offline_ref_qwen4_tp3 PRIVATE ${VJ_WARN} -UNDEBUG)
target_compile_definitions(test_offline_ref_qwen4_tp3 PRIVATE VEGAJET_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
add_test(NAME test_offline_ref_qwen4_tp3 COMMAND test_offline_ref_qwen4_tp3)
set_tests_properties(test_offline_ref_qwen4_tp3 PROPERTIES TIMEOUT 300)

add_executable(test_offline_ref_hy4_tp3 ${PROJECT_SOURCE_DIR}/tests/test_offline_ref_hy4_tp3.cpp)
target_include_directories(test_offline_ref_hy4_tp3 PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_offline_ref_hy4_tp3 PRIVATE vegajet_models vegajet_core Threads::Threads)
target_compile_options(test_offline_ref_hy4_tp3 PRIVATE ${VJ_WARN} -UNDEBUG)
target_compile_definitions(test_offline_ref_hy4_tp3 PRIVATE VEGAJET_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
add_test(NAME test_offline_ref_hy4_tp3 COMMAND test_offline_ref_hy4_tp3)
set_tests_properties(test_offline_ref_hy4_tp3 PROPERTIES TIMEOUT 300)

# The SSE/schema contract suite runs the compiled server (vj_mock_serve: core/server.cpp on the CPU MockEngine) and
# checks the routes, the SSE framing of both encoders, usage accounting and every error envelope. It takes no device
# access, no model file and no network beyond loopback, so it belongs in the plain CPU test set.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND AND TARGET vj_mock_serve)
    add_test(NAME test_serve_sse_contract
             COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/test_serve_sse_contract.py
                     --spawn $<TARGET_FILE:vj_mock_serve> --quiet
             WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(test_serve_sse_contract PROPERTIES TIMEOUT 300)
endif()
