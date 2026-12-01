# SPDX-License-Identifier: AGPL-3.0-only
# Keep lane wiring out of the shared top-level target list.
target_sources(vegajet_core PRIVATE core/config.cpp core/log.cpp)
add_executable(test_infra_config tests/test_infra_config.cpp)
target_link_libraries(test_infra_config PRIVATE vegajet_cli)
target_compile_options(test_infra_config PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME infra_config COMMAND test_infra_config)
set_tests_properties(infra_config PROPERTIES TIMEOUT 30)
if(Python3_FOUND)
    add_test(NAME infra_http_auth COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_SOURCE_DIR}/tests/test_infra_http_auth.py" "$<TARGET_FILE:vegajet>")
    set_tests_properties(infra_http_auth PROPERTIES TIMEOUT 45)
endif()
find_program(VJ_CLANG_FORMAT NAMES clang-format-18 clang-format)
find_program(VJ_CLANG_TIDY NAMES clang-tidy-18 clang-tidy)
set(VJ_INFRA_FORMAT_FILES core/config.hpp core/config.cpp core/vj_error.hpp
    core/log.hpp core/log.cpp core/api_auth.hpp tests/test_infra_config.cpp)
if(VJ_CLANG_FORMAT AND VJ_CLANG_TIDY)
    add_custom_target(lint
        COMMAND ${VJ_CLANG_FORMAT} --dry-run --Werror ${VJ_INFRA_FORMAT_FILES}
        COMMAND ${VJ_CLANG_TIDY} core/config.cpp core/log.cpp tests/test_infra_config.cpp -- -std=c++17 -I${CMAKE_SOURCE_DIR}
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" VERBATIM)
endif()
if(Python3_FOUND)
    # rig_queue.sh gives GPU jobs their card selection through VJ_GPU_DEVICES (subset) and keeps
    # VEGAJET_CARD_MASK; no device node is opened (temporary lock/result dirs).
    add_test(NAME test_rig_queue_env
             COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p "test_rig_queue_env*.py"
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(test_rig_queue_env PROPERTIES TIMEOUT 60)
endif()
