# SPDX-License-Identifier: AGPL-3.0-only
# VJ-216: portable remote-node client (vegajet_remote -> vegajet.exe). Client only: no vegajet_core, no KFD,
# no GPU, no HIP. The same sources build on Linux (BSD sockets) and Windows (Winsock2).
cmake_minimum_required(VERSION 3.18)
project(VegaJetRemoteClient VERSION 0.1.0 LANGUAGES CXX)

get_filename_component(VJ_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VEGAJET_REMOTE_WERROR "Treat compiler warnings as errors for the remote client" OFF)

set(VJ_REMOTE_SOURCES
    client_main.cpp
    http.cpp)
if(WIN32)
    list(APPEND VJ_REMOTE_SOURCES net_win.cpp)
else()
    list(APPEND VJ_REMOTE_SOURCES net_posix.cpp)
endif()

add_executable(vegajet_remote ${VJ_REMOTE_SOURCES})
target_include_directories(vegajet_remote PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VJ_REPO_ROOT}/core")

if(MSVC)
    target_compile_options(vegajet_remote PRIVATE /W4 /permissive-)
    if(VEGAJET_REMOTE_WERROR)
        target_compile_options(vegajet_remote PRIVATE /WX)
    endif()
else()
    target_compile_options(vegajet_remote PRIVATE -Wall -Wextra -Wpedantic)
    if(VEGAJET_REMOTE_WERROR)
        target_compile_options(vegajet_remote PRIVATE -Werror)
    endif()
endif()

if(WIN32)
    target_compile_definitions(vegajet_remote PRIVATE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
        _WIN32_WINNT=0x0601)
    target_link_libraries(vegajet_remote PRIVATE ws2_32)
endif()

set_target_properties(vegajet_remote PROPERTIES OUTPUT_NAME "vegajet")

# Standalone configure (the MinGW/MSVC client jobs) needs its own test registration; inside the top-level
# project the lane file is what includes this directory and ctest is already enabled.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    enable_testing()
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME test_remote_client
             COMMAND Python3::Interpreter "${VJ_REPO_ROOT}/tests/client/test_remote_client.py"
                     "$<TARGET_FILE:vegajet_remote>"
             WORKING_DIRECTORY "${VJ_REPO_ROOT}")
    set_tests_properties(test_remote_client PROPERTIES LABELS "client" TIMEOUT 120)
endif()
