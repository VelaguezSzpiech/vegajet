# SPDX-License-Identifier: AGPL-3.0-only
# Layer 1 + Layer 2 Unified VegaJet C++20 Spine (shared across qwen4, hy41, mistral-nano, deepseek)

add_library(vegajet_spine STATIC
    core/spine/thermal_guard.cpp
    core/spine/bar0_exchange.cpp
    core/spine/spec_cascade.cpp
    core/spine/sparse_indexer.cpp
    core/spine/engine_pack.cpp
)
target_include_directories(vegajet_spine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(vegajet_spine PUBLIC cxx_std_20)
target_compile_options(vegajet_spine PRIVATE -Wall -Wextra)

add_executable(test_spine tests/test_spine.cpp)
target_link_libraries(test_spine PRIVATE vegajet_spine)
target_compile_options(test_spine PRIVATE -Wall -Wextra -UNDEBUG)
add_test(NAME test_spine COMMAND test_spine)
set_tests_properties(test_spine PROPERTIES TIMEOUT 30)
