# SPDX-License-Identifier: AGPL-3.0-only
# Context headroom of the universal engine (core/vram_headroom.hpp): joins vegajet_core (the executor subtracts it from
# the weight budget), plus its CPU test.
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/vram_headroom.cpp)
add_executable(test_vram_headroom ${PROJECT_SOURCE_DIR}/tests/test_vram_headroom.cpp)
target_include_directories(test_vram_headroom PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_vram_headroom PRIVATE vegajet_models vegajet_core Threads::Threads)
target_compile_options(test_vram_headroom PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_vram_headroom COMMAND test_vram_headroom)
set_tests_properties(test_vram_headroom PROPERTIES TIMEOUT 60)
