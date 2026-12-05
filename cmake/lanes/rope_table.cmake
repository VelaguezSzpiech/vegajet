# SPDX-License-Identifier: AGPL-3.0-only
# RoPE inverse-frequency table (core/rope_table.cpp) and its exactness checks against ggml's rope.
target_sources(vegajet_models PRIVATE ${PROJECT_SOURCE_DIR}/core/rope_table.cpp)

add_executable(test_rope_table
    ${PROJECT_SOURCE_DIR}/tests/test_rope_table.cpp
)
target_link_libraries(test_rope_table PRIVATE vegajet_models Threads::Threads)
target_compile_options(test_rope_table PRIVATE ${VJ_WARN})
add_test(NAME test_rope_table COMMAND test_rope_table)
set_tests_properties(test_rope_table PROPERTIES TIMEOUT 60)
