# SPDX-License-Identifier: AGPL-3.0-only
# VJ-216 lane: portable remote-node client -> `vegajet_remote`, installed as vegajet(.exe).
# Client only: no vegajet_core, no KFD, no GPU, no HIP. It speaks HTTP to a VegaJet node.
# EXCLUDE_FROM_ALL keeps it out of the default GPU build; build it with `--target vegajet_remote`.
if(NOT TARGET vegajet_remote)
    add_subdirectory("${CMAKE_SOURCE_DIR}/client/win" "${CMAKE_BINARY_DIR}/client-win" EXCLUDE_FROM_ALL)
endif()
