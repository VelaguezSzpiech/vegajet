# SPDX-License-Identifier: AGPL-3.0-only
# Layer 1 + Layer 2 Unified VegaJet C++20 Spine (shared across qwen4, hy41, mistral-nano, deepseek)

add_library(vegajet_spine STATIC
    core/spine/thermal_guard.cpp
    core/spine/bar0_exchange.cpp
    core/spine/spec_cascade.cpp
    core/spine/sparse_indexer.cpp
    core/spine/engine_pack.cpp
    core/spine/sampler.cpp
    core/spine/reasoning.cpp
    core/spine/chat_format.cpp
    core/spine/vram_planner.cpp
)
target_include_directories(vegajet_spine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(vegajet_spine PUBLIC cxx_std_20)
target_compile_options(vegajet_spine PRIVATE -Wall -Wextra)

foreach(t IN ITEMS test_spine test_spine_v2)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE vegajet_spine)
    target_compile_options(${t} PRIVATE -Wall -Wextra -UNDEBUG)
    add_test(NAME ${t} COMMAND ${t})
    set_tests_properties(${t} PROPERTIES TIMEOUT 30)
endforeach()
