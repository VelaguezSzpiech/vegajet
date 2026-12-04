# SPDX-License-Identifier: AGPL-3.0-only
# Lane: offload_universal - host-side offload streamer plus the repacker's role/disk-format routing.
# The streamer serves Engram / PLE tables that do not fit VRAM from one shared read-only mapping per
# process; the routing test locks the role+disk decision table, the refusal cases and the load-time
# NaN-scale guard. CPU only: no device node is opened and nothing here is uploaded.

target_sources(vegajet_core PRIVATE
    ${PROJECT_SOURCE_DIR}/core/offload/engram_streamer.cpp)

vj_test(test_quant_role_routing)
target_compile_options(test_quant_role_routing PRIVATE -UNDEBUG)
