# SPDX-License-Identifier: AGPL-3.0-only
# VJ-215 step 2: embed the static web UI (ui/index.html, ui/app.js, ui/style.css) into vegajet_core so
# `vegajet serve` answers GET / and GET /ui/* from the binary (no filesystem read, no static-file handler).
#
# The header is generated at build time by cmake/generate_ui_assets.cmake (file(READ ... HEX) -> byte arrays);
# no new build dependency (no xxd, no Python). Editing an asset re-runs the generator and rebuilds server.cpp.
# This lane also registers the CPU route test test_server_ui.

set(VJ_UI_DIR "${CMAKE_SOURCE_DIR}/ui")
set(VJ_UI_HEADER "${CMAKE_BINARY_DIR}/generated/ui_assets.hpp")

execute_process(COMMAND git rev-parse --short HEAD
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                OUTPUT_VARIABLE VJ_UI_GIT
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
                RESULT_VARIABLE VJ_UI_GIT_RC)
if(NOT VJ_UI_GIT_RC EQUAL 0 OR VJ_UI_GIT STREQUAL "")
    set(VJ_UI_GIT "dev")
endif()
set(VJ_UI_ETAG "ui-${VJ_UI_GIT}")

add_custom_command(
    OUTPUT "${VJ_UI_HEADER}"
    COMMAND ${CMAKE_COMMAND}
            "-DVJ_UI_DIR=${VJ_UI_DIR}"
            "-DVJ_UI_OUT=${VJ_UI_HEADER}"
            "-DVJ_UI_ETAG=${VJ_UI_ETAG}"
            -P "${CMAKE_SOURCE_DIR}/cmake/generate_ui_assets.cmake"
    DEPENDS "${VJ_UI_DIR}/index.html" "${VJ_UI_DIR}/app.js" "${VJ_UI_DIR}/style.css"
            "${CMAKE_SOURCE_DIR}/cmake/generate_ui_assets.cmake"
    COMMENT "Embedding ui/ assets into ui_assets.hpp"
    VERBATIM)

# Listing the generated header as a source of the target that includes it gives CMake the build edge.
target_sources(vegajet_core PRIVATE "${VJ_UI_HEADER}")

# Route test: starts the server on loopback with a mock generator and checks the embedded assets.
add_executable(test_server_ui tests/test_server_ui.cpp)
target_link_libraries(test_server_ui PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_server_ui PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_server_ui COMMAND test_server_ui)
set_tests_properties(test_server_ui PROPERTIES TIMEOUT 120)

# VJ-215 step 3: the /vj/v1/* JSON routes (rig, plan, advisor placeholder, logs). The bodies live in
# cli/ui_api.cpp so vegajet_core keeps no planner/hardware dependency: vj_planner, vj_gpu_family and the
# metadata-only placement are linked into vegajet_cli (and therefore into this route test) instead.
target_sources(vegajet_cli PRIVATE ${CMAKE_SOURCE_DIR}/cli/ui_api.cpp)
target_sources(vegajet_core PRIVATE ${CMAKE_SOURCE_DIR}/core/cors.cpp)
target_link_libraries(vegajet_cli PUBLIC vj_planner vj_gpu_family vj_placement)

add_executable(test_server_vj_api tests/test_server_vj_api.cpp)
target_link_libraries(test_server_vj_api PRIVATE vegajet_cli Threads::Threads)
target_compile_options(test_server_vj_api PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_server_vj_api COMMAND test_server_vj_api ${CMAKE_SOURCE_DIR}/tests/fixtures/sysfs)
set_tests_properties(test_server_vj_api PROPERTIES TIMEOUT 120)

# The advisor ranks the reference catalog from a literal key list; this keeps it in step with planner/catalog.cpp.
if(Python3_FOUND)
    add_test(NAME test_advisor_catalog
             COMMAND Python3::Interpreter -m unittest tests.python.test_advisor_catalog
             WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    set_tests_properties(test_advisor_catalog PROPERTIES
                         ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1"
                         LABELS "ui")
endif()
