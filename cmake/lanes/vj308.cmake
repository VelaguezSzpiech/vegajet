# SPDX-License-Identifier: AGPL-3.0-only
# Lane: vj308 (VJ-308 Live USB appliance).
#
# Static CPU checks of the mkosi recipe in live/: the configs must parse as INI,
# the package set must carry the kernel/linux-firmware/vegajet payload and no
# toolchain or DKMS, the node unit must bind localhost, first boot must dry-run
# the wizard before applying it, every script must pass `bash -n` (shellcheck too
# when it is installed -- it is optional, so the test skips without it), and no
# secret, home path or hardware id may be committed.
#
# No image is built here: mkosi needs root and network. The build is documented
# in live/README.md and wrapped by tools/live_build.sh.
if(Python3_FOUND)
  add_test(NAME live_config
           COMMAND Python3::Interpreter -B -m unittest discover
                   -s tests/python -p "test_live_config*.py" -v
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(live_config PROPERTIES TIMEOUT 180)
else()
  message(STATUS "Python3 interpreter not found: VJ-308 live recipe test is not registered")
endif()
