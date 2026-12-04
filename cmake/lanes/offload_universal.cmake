# SPDX-License-Identifier: AGPL-3.0-only
# Lane: offload_universal - host-side offload streamer plus the repacker's role/disk-format routing.
# The streamer serves Engram / PLE tables that do not fit VRAM from one shared read-only mapping per
# process; the routing test locks the role+disk decision table, the refusal cases and the load-time
# NaN-scale guard. CPU only: no device node is opened and nothing here is uploaded.

target_sources(vegajet_core PRIVATE
    ${PROJECT_SOURCE_DIR}/core/offload/engram_streamer.cpp)

# DP=N workers must share one read-only mapping of a host Engram table rather than one copy each.
add_executable(test_engram_shared ${PROJECT_SOURCE_DIR}/tests/test_engram_shared.cpp)
target_include_directories(test_engram_shared PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_engram_shared PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_engram_shared PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_engram_shared COMMAND test_engram_shared)
set_tests_properties(test_engram_shared PROPERTIES TIMEOUT 120)

vj_test(test_quant_role_routing)
target_compile_options(test_quant_role_routing PRIVATE -UNDEBUG)
