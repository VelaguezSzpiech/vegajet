# SPDX-License-Identifier: AGPL-3.0-only
# VJ-105 (golden capture/compare tooling) and VJ-203 (logprob dump) CPU tests. Nothing here needs a GPU or a model:
# the capture is exercised through --dry-run and mocked steps, the comparison on synthetic golden directories, and
# the sampler dump on synthetic logits.
add_executable(test_sampler_logits_dump tests/test_sampler_logits_dump.cpp)
target_link_libraries(test_sampler_logits_dump PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_sampler_logits_dump PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_sampler_logits_dump COMMAND test_sampler_logits_dump)
set_tests_properties(test_sampler_logits_dump PROPERTIES TIMEOUT 120)

if(Python3_FOUND)
    add_test(NAME golden_tools_cpu
             COMMAND Python3::Interpreter -m unittest discover -s tests -p "test_golden_tools.py" -v)
    set_tests_properties(golden_tools_cpu PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 180)
else()
    message(STATUS "Python3 interpreter not found: golden tooling CPU tests are not registered")
endif()
