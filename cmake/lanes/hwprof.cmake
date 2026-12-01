# SPDX-License-Identifier: AGPL-3.0-only
# Fast CPU inventory and qualification tests: no vegajet_core, models, HIP or device nodes.
add_library(vj_gpu_family STATIC
    ${PROJECT_SOURCE_DIR}/core/gpu_family.cpp
    ${PROJECT_SOURCE_DIR}/core/hardware_report.cpp
    ${PROJECT_SOURCE_DIR}/core/qualify.cpp
    ${PROJECT_SOURCE_DIR}/core/gpu_select.cpp
    ${PROJECT_SOURCE_DIR}/core/gguf_reader.cpp
    ${PROJECT_SOURCE_DIR}/core/hsaco_bundle.cpp)
target_include_directories(vj_gpu_family PUBLIC ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_compile_features(vj_gpu_family PUBLIC cxx_std_17)
target_compile_options(vj_gpu_family PRIVATE -Wall -Wextra -Wpedantic)
add_executable(test_gpu_family ${PROJECT_SOURCE_DIR}/tests/test_gpu_family.cpp)
target_link_libraries(test_gpu_family PRIVATE vj_gpu_family)
add_test(NAME test_gpu_family COMMAND test_gpu_family ${PROJECT_SOURCE_DIR}/tests/fixtures/sysfs)
add_executable(test_qualify ${PROJECT_SOURCE_DIR}/tests/test_qualify.cpp)
target_link_libraries(test_qualify PRIVATE vj_gpu_family)
add_test(NAME test_qualify COMMAND test_qualify ${PROJECT_SOURCE_DIR}/tests/fixtures/sysfs)
target_sources(vegajet PRIVATE ${PROJECT_SOURCE_DIR}/cli/hardware_report.cpp)
target_link_libraries(vegajet PRIVATE vj_gpu_family)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME test_hardware_report COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/test_hardware_report.py
    $<TARGET_FILE:vegajet> ${PROJECT_SOURCE_DIR}/tests/fixtures/sysfs)
add_test(NAME test_qualify_report COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/test_qualify_report.py
    $<TARGET_FILE:vegajet> ${PROJECT_SOURCE_DIR}/tests/fixtures/sysfs
    ${PROJECT_SOURCE_DIR}/docs/schemas/qualify-report.schema.json
    ${PROJECT_SOURCE_DIR}/tools/qualify_aggregate.py)
set_tests_properties(test_gpu_family test_qualify test_hardware_report test_qualify_report PROPERTIES TIMEOUT 90)
