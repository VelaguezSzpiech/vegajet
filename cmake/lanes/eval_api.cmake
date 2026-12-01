# SPDX-License-Identifier: AGPL-3.0-only
# VJ-202 / VJ-221 CPU tests. The Python tests start an in-process http.server
# mock, so they need neither a GPU nor a built C++ binary.
if(Python3_FOUND)
    add_test(NAME vj_eval_cpu
             COMMAND Python3::Interpreter -m unittest discover -s tests -p "test_vj_eval.py" -v)
    add_test(NAME vj_eval_client_cpu
             COMMAND Python3::Interpreter -m unittest discover -s tests -p "test_eval_client.py" -v)
    set_tests_properties(vj_eval_cpu vj_eval_client_cpu PROPERTIES
                         WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                         TIMEOUT 180)
else()
    message(STATUS "Python3 interpreter not found: vj-eval CPU tests are not registered")
endif()

# VJ-202: OpenAI-compatible logprobs/top_logprobs on the HTTP wire (moved from the top-level CMakeLists.txt,
# lane rule; from lane/server/advisor-jobs-logprobs 0945759).
vj_test(test_server_logprobs)
