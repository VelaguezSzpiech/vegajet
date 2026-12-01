# SPDX-License-Identifier: AGPL-3.0-only
# VJ-201 load-time .vjpack hook (owner-approved 2026-12-01): the decision logic behind the frozen runner's pack
# calls (core/vjpack_load.cpp) and its CPU tests. No device is opened here.
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/vjpack_load.cpp)

add_executable(test_vjpack_load tests/test_vjpack_load.cpp)
target_link_libraries(test_vjpack_load PRIVATE vegajet_core)
target_compile_options(test_vjpack_load PRIVATE ${VJ_WARN})
add_test(NAME test_vjpack_load COMMAND test_vjpack_load)
set_tests_properties(test_vjpack_load PROPERTIES TIMEOUT 600)
