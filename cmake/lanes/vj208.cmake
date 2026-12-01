# SPDX-License-Identifier: AGPL-3.0-only
# Fixed-slot CPU backend: no GPU/HIP dependencies.
find_package(Threads REQUIRED)
target_sources(vegajet_core PRIVATE core/offload/cpu_ring_backend.cpp)
target_include_directories(vegajet_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(vegajet_core PUBLIC Threads::Threads)
add_executable(test_cpu_ring_backend tests/test_cpu_ring_backend.cpp)
target_link_libraries(test_cpu_ring_backend PRIVATE vegajet_core)
target_compile_options(test_cpu_ring_backend PRIVATE -UNDEBUG -ffp-contract=off -Wall -Wextra -Werror)
set_source_files_properties(core/offload/cpu_ring_backend.cpp PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Werror;-ffp-contract=off")
add_test(NAME cpu_ring_backend COMMAND test_cpu_ring_backend)
set_tests_properties(cpu_ring_backend PROPERTIES TIMEOUT 60)

if(Python3_FOUND)
  add_test(NAME test_vj208_qualify_harness
           COMMAND Python3::Interpreter -B -m unittest discover
                   -s tests -p "test_vj208_qualify_harness*.py" -v
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
