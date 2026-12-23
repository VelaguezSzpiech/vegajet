# SPDX-License-Identifier: AGPL-3.0-only
# Print the .hsaco registration manifest through CMake itself (no text scanning), one TSV row per entry in
# registration order:  name <TAB> src <TAB> lane <TAB> flags(;-joined) <TAB> when_exists(;-joined) <TAB> missing_message
#
#   cmake -DVJ_HSACO_LIST_OUT=<file> [-DVJ_HSACO_MANIFEST=<manifest.cmake>] -P cmake/hsaco_manifest_list.cmake
#
# Used by tests/test_hsaco_manifest.py and tests/test_hsaco_upstream.py, and usable by a controller that needs
# the exact native target inventory without configuring a GPU build (hsaco_<name> for every row).
# Exits non-zero on any manifest error (duplicate, malformed, empty).
cmake_minimum_required(VERSION 3.20)
if(NOT VJ_HSACO_LIST_OUT)
    message(FATAL_ERROR "usage: cmake -DVJ_HSACO_LIST_OUT=<file> [-DVJ_HSACO_MANIFEST=<file>] -P hsaco_manifest_list.cmake")
endif()
if(NOT VJ_HSACO_MANIFEST)
    set(VJ_HSACO_MANIFEST "${CMAKE_CURRENT_LIST_DIR}/hsaco_manifest.cmake")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/hsaco_registry.cmake")
include("${VJ_HSACO_MANIFEST}")
vj_hsaco_names(_names)
set(_rows "")
foreach(_n IN LISTS _names)
    vj_hsaco_load(${_n} _e)
    string(APPEND _rows "${_n}\t${_e_SRC}\t${_e_LANE}\t${_e_FLAGS}\t${_e_WHEN_EXISTS}\t${_e_MISSING_MESSAGE}\n")
endforeach()
file(WRITE "${VJ_HSACO_LIST_OUT}" "${_rows}")
