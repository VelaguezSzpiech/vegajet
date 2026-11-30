# SPDX-License-Identifier: AGPL-3.0-only
# VJ-216 lane: portable remote-node client -> `vegajet_remote`, installed as vegajet(.exe).
# Client only: no vegajet_core, no KFD, no GPU, no HIP. It speaks HTTP to a VegaJet node.
# Built by default (small, no GPU deps) so the full ctest run has the binary its test needs.
if(NOT TARGET vegajet_remote)
    add_subdirectory("${CMAKE_SOURCE_DIR}/client/win" "${CMAKE_BINARY_DIR}/client-win")
endif()
