# SPDX-License-Identifier: AGPL-3.0-only
# Lane: vj218 (doctor --fix + verified model download, CPU only).
target_sources(vegajet_core PRIVATE core/doctor_fix.cpp)

add_executable(test_doctor_fix tests/test_doctor_fix.cpp)
target_compile_options(test_doctor_fix PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(test_doctor_fix PRIVATE vegajet_models Threads::Threads)
add_test(NAME test_doctor_fix COMMAND test_doctor_fix)
set_tests_properties(test_doctor_fix PROPERTIES TIMEOUT 120)

if(Python3_FOUND)
  add_test(NAME test_vegajet_models
           COMMAND Python3::Interpreter -B -m unittest discover
                   -s tests/python -p "test_vegajet_models*.py" -v
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
