# The checked-in Nano skill and fake loopback backends are sufficient on clean CPU CI.
if(Python3_FOUND)
    add_test(NAME test_swarm_workload
             COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s tests -p test_swarm_workload.py
             WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    set_tests_properties(test_swarm_workload PROPERTIES TIMEOUT 180)
endif()
