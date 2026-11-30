# SPDX-License-Identifier: AGPL-3.0-only
# Lane: fit (VJ-214 advisor + VJ-219 error catalogue, CPU only).
if(Python3_FOUND)
  add_test(NAME test_vegajet_fit
           COMMAND Python3::Interpreter -B -m unittest discover
                   -s tests/python -p "test_vegajet_fit*.py" -v
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
