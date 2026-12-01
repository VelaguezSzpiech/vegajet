# SPDX-License-Identifier: AGPL-3.0-only
add_library(vj_xgmi STATIC
    ${PROJECT_SOURCE_DIR}/core/transport/xgmi_topology.cpp
    ${PROJECT_SOURCE_DIR}/core/transport/xgmi_peer.cpp)
target_include_directories(vj_xgmi PUBLIC ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_compile_features(vj_xgmi PUBLIC cxx_std_17)
target_link_libraries(vj_xgmi PUBLIC Threads::Threads)
target_compile_options(vj_xgmi PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(test_xgmi ${PROJECT_SOURCE_DIR}/tests/test_xgmi.cpp)
target_link_libraries(test_xgmi PRIVATE vj_xgmi)
target_compile_options(test_xgmi PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME vj300_xgmi COMMAND test_xgmi ${PROJECT_SOURCE_DIR}/tests/fixtures/sysfs)
set_tests_properties(vj300_xgmi PROPERTIES TIMEOUT 30)
add_executable(vj_xgmi_links ${PROJECT_SOURCE_DIR}/tests/xgmi_links.cpp)
target_link_libraries(vj_xgmi_links PRIVATE vj_xgmi)
target_compile_options(vj_xgmi_links PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME vj300_links COMMAND vj_xgmi_links
    ${PROJECT_SOURCE_DIR}/tests/fixtures/sysfs/mi50_xgmi_hive_x2 2)
add_test(NAME vj300_links_pcie COMMAND vj_xgmi_links
    ${PROJECT_SOURCE_DIR}/tests/fixtures/sysfs/mi50_pcie_x2 2)
set_tests_properties(vj300_links PROPERTIES PASS_REGULAR_EXPRESSION "XGMI_LINK_DETECTION_PASS")
set_tests_properties(vj300_links_pcie PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME vj300_links_mask COMMAND ${CMAKE_COMMAND} -E env VEGAJET_CARD_MASK=0,2
    $<TARGET_FILE:vj_xgmi_links> ${PROJECT_SOURCE_DIR}/tests/fixtures/sysfs/mi50_xgmi_hive_x4 2)
set_tests_properties(vj300_links_mask PROPERTIES PASS_REGULAR_EXPRESSION "XGMI_LINK_DETECTION_PASS")
