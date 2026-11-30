# SPDX-License-Identifier: AGPL-3.0-only
# Lane: vj220 docs (QUICKSTART + TROUBLESHOOTING, CPU only).
#
# The container matrix (tools/docs_distro_test.sh) needs podman or docker plus
# network access, so it is a manual step, not a ctest:
#   tools/docs_distro_test.sh                     # all three distros
#   tools/docs_distro_test.sh --distro ubuntu-24.04
if(Python3_FOUND)
  add_test(NAME test_docs_commands
           COMMAND Python3::Interpreter -B -m unittest discover
                   -s tests/python -p "test_docs_commands*.py" -v
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
