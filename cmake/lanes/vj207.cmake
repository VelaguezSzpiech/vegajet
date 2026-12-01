# SPDX-License-Identifier: AGPL-3.0-only
# VJ-207: additive measured-retention facade; no runtime/GPU dependency.
target_sources(vj_planner PRIVATE planner/measured_quality.cpp)
add_executable(vj_autocut_test tests/test_autocut.cpp)
target_link_libraries(vj_autocut_test PRIVATE vj_planner)
target_compile_options(vj_autocut_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME autocut_unit COMMAND vj_autocut_test "${PROJECT_SOURCE_DIR}/tests/fixtures/autocut")
add_test(NAME autocut_cli COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tests/test_autocut_cli.py"
    --exe $<TARGET_FILE:vegajet>)
set_tests_properties(autocut_unit autocut_cli PROPERTIES TIMEOUT 120)
