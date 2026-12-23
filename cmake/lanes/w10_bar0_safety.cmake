# w10 audit: offline BAR0 epoch/fence/flag-ring safety regression for DS41 verify (M=4/M=6) and decode paths.
add_executable(test_ds41_verify_bar0_safety tests/test_ds41_verify_bar0_safety.cpp)
target_include_directories(test_ds41_verify_bar0_safety PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_verify_bar0_safety PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_verify_bar0_safety PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_verify_bar0_safety COMMAND test_ds41_verify_bar0_safety)
set_tests_properties(test_ds41_verify_bar0_safety PROPERTIES TIMEOUT 300)
