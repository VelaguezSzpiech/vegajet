# SPDX-License-Identifier: AGPL-3.0-only
# SDMA copy queue for the VegaJet KFD runtime (VJ-208 return path, VJ-400 H2D upload adapter).
#
# The pure half (core/sdma_packets.hpp: SDMA v4.0 packet encoding, byte-ring arithmetic, chunk planning) is
# host-only code and is unit tested in the CPU build. The device half lives in core/kfd_runtime.cpp
# (Device::create_sdma_queue / Device::sdma_copy, compiled only under !VEGAJET_CPU_ONLY) and is exercised on
# the rig by vj208_offload_bench --mode kfd-sdma.
add_executable(test_sdma_packets tests/test_sdma_packets.cpp)
target_include_directories(test_sdma_packets PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_options(test_sdma_packets PRIVATE ${VJ_WARN} -Werror -UNDEBUG)
add_test(NAME test_sdma_packets COMMAND test_sdma_packets)
set_tests_properties(test_sdma_packets PROPERTIES TIMEOUT 30)
