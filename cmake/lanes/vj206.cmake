# SPDX-License-Identifier: AGPL-3.0-only
# VJ-206: q(p) bisection driver and .vjscore format tests. Pure Python: the
# suite runs an in-process HTTP mock per point, so there is no build step and
# no GPU.
if(Python3_FOUND)
    add_test(NAME vj_score_cpu
             COMMAND Python3::Interpreter -m unittest discover -s tests -p "test_vj_score.py" -v)
    set_tests_properties(vj_score_cpu PROPERTIES
                         WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                         TIMEOUT 300)
else()
    message(STATUS "Python3 interpreter not found: vj-score CPU tests are not registered")
endif()
