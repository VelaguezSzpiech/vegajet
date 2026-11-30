# SPDX-License-Identifier: AGPL-3.0-only
# Lane: vj221 (router recipes — config shape vs. openapi.yaml and request replay
# against tests/mock_v1_server.py; SDK scripts run only if the packages exist).
if(Python3_FOUND)
  add_test(NAME router_recipes_cpu
           COMMAND Python3::Interpreter -B -m unittest discover
                   -s tests/python -p "test_router_recipes.py" -v
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(router_recipes_cpu PROPERTIES TIMEOUT 180)
else()
  message(STATUS "Python3 interpreter not found: VJ-221 router recipe test is not registered")
endif()
