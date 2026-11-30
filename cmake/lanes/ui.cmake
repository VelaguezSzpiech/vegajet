# SPDX-License-Identifier: AGPL-3.0-only
# VJ-215 lane: the web UI is plain HTML/CSS/JS (ui/), so its "build" is a static check run by Python.
# No C++ target and no asset step here; serving the files from the vegajet binary is the documented next step.
if(Python3_FOUND)
    add_test(NAME test_ui_static
             COMMAND Python3::Interpreter -m unittest tests.python.test_ui_static
             WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    set_tests_properties(test_ui_static PROPERTIES
                         ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1"
                         LABELS "ui")
endif()
