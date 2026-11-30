# SPDX-License-Identifier: AGPL-3.0-only
# Retry wrapper used by cmake/lanes/quarantine.cmake for tests that are known-flaky.
# Runs an already-built test executable up to REPEAT_UNTIL_PASS times (default 2) and passes as soon as
# one attempt succeeds. Plain `ctest` needs no extra flags: the retry lives in the test command itself.
#
#   cmake -DTEST_EXE=<path> [-DREPEAT_UNTIL_PASS=2] -P cmake/vj_retry_test.cmake
if(NOT DEFINED TEST_EXE)
    message(FATAL_ERROR "vj_retry_test: -DTEST_EXE=<path to test executable> is required")
endif()
if(NOT DEFINED REPEAT_UNTIL_PASS)
    set(REPEAT_UNTIL_PASS 2)
endif()
set(attempt 0)
while(attempt LESS REPEAT_UNTIL_PASS)
    math(EXPR attempt "${attempt} + 1")
    execute_process(COMMAND "${TEST_EXE}" RESULT_VARIABLE rc)
    if(rc EQUAL 0)
        if(attempt GREATER 1)
            message(STATUS "vj_retry_test: passed on attempt ${attempt} of ${REPEAT_UNTIL_PASS} "
                           "(earlier attempt failed: quarantined flake)")
        endif()
        return()
    endif()
    message(STATUS "vj_retry_test: attempt ${attempt} of ${REPEAT_UNTIL_PASS} failed (${rc})")
endwhile()
message(FATAL_ERROR "vj_retry_test: ${TEST_EXE} failed ${REPEAT_UNTIL_PASS} attempt(s)")
