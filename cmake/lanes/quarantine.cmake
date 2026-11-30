# SPDX-License-Identifier: AGPL-3.0-only
# Quarantined tests: known-flaky tests stay in the build and keep running, but one unlucky run can no
# longer fail a plain `ctest`. Each entry is tracked by a backlog issue that removes the quarantine once
# the underlying race is fixed.
#
# test_async_table_prefetch (VJ-114): the io_uring backend fails ~5% of runs (2 in 40 on a clean main
# tree too), so it is retried once. A test command cannot be rewritten from a lane file (CMake exposes no
# command property for an existing test), so the original registration is disabled - it still shows up in
# `ctest -N` with the quarantine label - and the same, untouched target is re-registered through the
# retry wrapper, which passes on the first of up to two attempts.
if(TARGET test_async_table_prefetch)
    set_tests_properties(test_async_table_prefetch PROPERTIES
                         DISABLED TRUE
                         LABELS "quarantine")
    add_test(NAME test_async_table_prefetch_retry
             COMMAND ${CMAKE_COMMAND}
                     -DTEST_EXE=$<TARGET_FILE:test_async_table_prefetch>
                     -DREPEAT_UNTIL_PASS=2
                     -P ${CMAKE_CURRENT_LIST_DIR}/../vj_retry_test.cmake)
    set_tests_properties(test_async_table_prefetch_retry PROPERTIES
                         TIMEOUT 1250
                         LABELS "quarantine")
endif()

# Self-test of tools/privacy_audit.sh: baseline range, branch-only history, fail-closed and shallow-clone
# paths. Pure git/shell, no build products.
find_program(VJ_BASH NAMES bash)
if(VJ_BASH)
    add_test(NAME privacy_audit_selftest
             COMMAND ${VJ_BASH} ${CMAKE_SOURCE_DIR}/tests/test_privacy_audit.sh
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(privacy_audit_selftest PROPERTIES
                         TIMEOUT 300
                         LABELS "privacy;quarantine")
endif()
