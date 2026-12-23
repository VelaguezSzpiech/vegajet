# SPDX-License-Identifier: AGPL-3.0-only
# Serve-layer end to end on the universal VM engine, CPU only. tests/test_universal_serve_e2e.cpp boots
# core/server on an ephemeral loopback port behind universal::open_executor with a host MockBackend, so it covers
# /v1/models, non-streaming and SSE /v1/chat/completions, non-streaming and SSE /v1/messages and B = 1..4 in-flight
# requests without opening /dev/kfd or taking a gpuq slot.
add_executable(test_universal_serve_e2e ${PROJECT_SOURCE_DIR}/tests/test_universal_serve_e2e.cpp)
target_include_directories(test_universal_serve_e2e PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_universal_serve_e2e PRIVATE vegajet_models vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_universal_serve_e2e PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_universal_serve_e2e COMMAND test_universal_serve_e2e)
set_tests_properties(test_universal_serve_e2e PROPERTIES TIMEOUT 300)

# The run scorecard belongs with the run it scores: telemetry CSV + sweep stderr -> JSON/markdown. The tool takes
# no device access at all, so this stays a plain CPU test.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME test_universal_bench_report
             COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test_universal_bench_report.py
             WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(test_universal_bench_report PROPERTIES TIMEOUT 120)
endif()
