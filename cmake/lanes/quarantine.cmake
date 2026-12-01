# SPDX-License-Identifier: AGPL-3.0-only
# VJ-114's async prefetch quarantine was removed after repeat/stress verification.
# Keep the independent privacy audit self-test registered.

# Self-test of tools/privacy_audit.sh: baseline range, branch-only history, fail-closed and shallow-clone
# paths. Pure git/shell, no build products.
find_program(VJ_BASH NAMES bash)
if(VJ_BASH)
    add_test(NAME privacy_audit_selftest
             COMMAND ${VJ_BASH} ${CMAKE_SOURCE_DIR}/tests/test_privacy_audit.sh
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(privacy_audit_selftest PROPERTIES
                         TIMEOUT 300
                         LABELS "privacy")
endif()
