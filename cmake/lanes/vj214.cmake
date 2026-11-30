# SPDX-License-Identifier: AGPL-3.0-only
# Lane: vj214 (signed model catalog: Ed25519 signing tool, verification hook and the
# hourly-discovery / daily-scores publishing job, CPU only).
if(Python3_FOUND)
  add_test(NAME test_catalog_sign
           COMMAND Python3::Interpreter -B -m unittest discover
                   -s tests/python -p "test_catalog_sign*.py" -v
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
else()
  message(STATUS "Python3 interpreter not found: catalog signing CPU tests are not registered")
endif()
