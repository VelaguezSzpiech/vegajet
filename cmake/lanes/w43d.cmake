# W43D: CPU regressions for zero-flag DS4.1 serve defaults, FAST_PREFILL + VEGAJET_DS41_VERIFY coexistence,
# and spaced-DSML OpenAI tool_calls streaming.
add_executable(test_serve_ds41_dsml_sse tests/test_serve_ds41_dsml_sse.cpp)
target_link_libraries(test_serve_ds41_dsml_sse PRIVATE vegajet_models Threads::Threads)
target_compile_options(test_serve_ds41_dsml_sse PRIVATE ${VJ_WARN})
add_test(NAME test_serve_ds41_dsml_sse COMMAND test_serve_ds41_dsml_sse)
set_tests_properties(test_serve_ds41_dsml_sse PROPERTIES TIMEOUT 120)

add_executable(test_ds41_fast_prefill tests/test_ds41_prefill_safety.cpp)
target_link_libraries(test_ds41_fast_prefill PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_definitions(test_ds41_fast_prefill PRIVATE VJ_W43D_FAST_PREFILL_ONLY)
target_compile_options(test_ds41_fast_prefill PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_fast_prefill COMMAND test_ds41_fast_prefill)
set_tests_properties(test_ds41_fast_prefill PROPERTIES TIMEOUT 300)
