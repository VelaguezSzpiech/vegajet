# SPDX-License-Identifier: AGPL-3.0-only
# Device implementation is reused verbatim; engine plans never enter the .so.
target_sources(vegajet_core PRIVATE core/kfd_execute.cpp)
enable_language(C)

function(vj403_library target cpu_stub)
    add_library(${target} SHARED core/kfd_runtime.cpp core/kfd_capi.cpp
        core/gpu_select.cpp core/host_preflight.cpp core/vram_planner.cpp core/hsaco_gate.cpp core/grid_planner.cpp
        core/hsaco_bundle.cpp)
    target_include_directories(${target} PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
        PRIVATE "${PROJECT_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/generated")
    target_link_libraries(${target} PRIVATE Threads::Threads)
    target_compile_options(${target} PRIVATE ${VJ_WARN} -Werror -fvisibility=hidden -fvisibility-inlines-hidden)
    # Debug info makes libabigail's type/layout gate useful even in Release CI.
    target_compile_options(${target} PRIVATE -g)
    target_link_options(${target} PRIVATE -Wl,--no-undefined
        "-Wl,--version-script=${PROJECT_SOURCE_DIR}/abi/vegajet_kfd.map")
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${PROJECT_SOURCE_DIR}/abi/vegajet_kfd.map")
    set_target_properties(${target} PROPERTIES VERSION 1.0.0 SOVERSION 1)
    if(cpu_stub)
        target_compile_definitions(${target} PRIVATE VEGAJET_CPU_ONLY=1)
    endif()
endfunction()

# A distinct CPU stub is always available for ABI tooling, even in a GPU build.
vj403_library(vegajet_kfd_stub TRUE)
if(NOT VEGAJET_CPU_ONLY)
    vj403_library(vegajet_kfd FALSE)
    set_target_properties(vegajet_kfd PROPERTIES OUTPUT_NAME vegajet-kfd)
    install(TARGETS vegajet_kfd LIBRARY DESTINATION lib)
    set(vj403_consumer_library vegajet_kfd)
else()
    set(vj403_consumer_library vegajet_kfd_stub)
endif()
install(FILES include/vegajet/kfd.h DESTINATION include/vegajet)

add_executable(vj_kfd_devices sdk/examples/kfd_devices.c)
set_target_properties(vj_kfd_devices PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)
target_link_libraries(vj_kfd_devices PRIVATE ${vj403_consumer_library})
target_compile_options(vj_kfd_devices PRIVATE ${VJ_WARN} -Werror)

add_executable(test_kfd_cabi tests/test_kfd_cabi.c)
set_target_properties(test_kfd_cabi PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)
target_link_libraries(test_kfd_cabi PRIVATE vegajet_kfd_stub)
target_compile_options(test_kfd_cabi PRIVATE ${VJ_WARN} -Werror -UNDEBUG)
add_test(NAME test_kfd_cabi COMMAND test_kfd_cabi)
add_executable(test_kfd_capi_mock tests/test_kfd_capi_mock.cpp core/kfd_capi.cpp core/gpu_select.cpp)
target_compile_definitions(test_kfd_capi_mock PRIVATE VJ_KFD_MOCK_INSPECT_LEASES=1)
target_include_directories(test_kfd_capi_mock PRIVATE "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/include")
target_compile_options(test_kfd_capi_mock PRIVATE ${VJ_WARN} -Werror -UNDEBUG)
add_test(NAME test_kfd_capi_mock COMMAND test_kfd_capi_mock)
add_test(NAME test_kfd_abi_gate COMMAND Python3::Interpreter
    "${PROJECT_SOURCE_DIR}/tests/test_kfd_abi_gate.py" "$<TARGET_FILE:vegajet_kfd_stub>"
    "${CMAKE_C_COMPILER}" "${CMAKE_CXX_COMPILER}")
add_test(NAME test_kfd_abi_symbols COMMAND bash "${PROJECT_SOURCE_DIR}/tools/abi_check.sh"
    "$<TARGET_FILE:vegajet_kfd_stub>")
# Validate the actual layered header with no transitive ops dependency.
add_executable(test_kfd_device_header tests/test_kfd_device_header.cpp)
target_include_directories(test_kfd_device_header PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_options(test_kfd_device_header PRIVATE ${VJ_WARN} -Werror)
add_test(NAME test_kfd_device_header COMMAND test_kfd_device_header)
if(VEGAJET_CPU_ONLY)
    add_test(NAME test_kfd_devices_stub COMMAND vj_kfd_devices --expect 0)
endif()
