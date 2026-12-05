# SPDX-License-Identifier: AGPL-3.0-only
# Lane: slice5_tiering - host weight tiering for models larger than VRAM: one read-only mapping of the
# weight file, per-layer madvise WILLNEED/PAGEOUT window, io_uring + O_DIRECT 2 MiB streaming with the
# preadv fallback, x16-only bulk H2D selection and the split between VRAM and the host tier. CPU only: no
# device node is opened and nothing is uploaded here.

target_sources(vegajet_core PRIVATE
    ${PROJECT_SOURCE_DIR}/core/host_tiering.cpp)

add_executable(test_host_tiering ${PROJECT_SOURCE_DIR}/tests/test_host_tiering.cpp)
target_include_directories(test_host_tiering PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_host_tiering PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_host_tiering PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_host_tiering COMMAND test_host_tiering)
set_tests_properties(test_host_tiering PROPERTIES TIMEOUT 120)
