# SPDX-License-Identifier: AGPL-3.0-only
# VJ-201 .vjpack upload bridge: portable streaming uploader test. Moved here from the top-level
# CMakeLists.txt (lane rule) and split from lane/runtime/vj201-gpu-upload 8d10b56; the KFD-backed sink
# is registered separately so it only compiles into the gfx906 (non-CPU-only) build.
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/vjpack_upload.cpp)

# Links vegajet_core only (not vjpack) so cache/gguf symbols resolve exactly once.
add_executable(test_vjpack_upload tests/test_vjpack_upload.cpp)
target_link_libraries(test_vjpack_upload PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_vjpack_upload PRIVATE ${VJ_WARN})
add_test(NAME test_vjpack_upload COMMAND test_vjpack_upload)
set_tests_properties(test_vjpack_upload PROPERTIES TIMEOUT 60)
