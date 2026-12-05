# SPDX-License-Identifier: AGPL-3.0-only
# Parallel routed-expert repack: WeightStreamer::image_experts must equal the engine's serial loop (one image()
# per expert, then concatenate the parts plane by plane) byte for byte, for TP=3 32-row splits and 1/2/7 workers.
# CPU only, synthetic GGUF fixtures, no model paths.
add_executable(test_vm_weight_upload_parallel ${PROJECT_SOURCE_DIR}/tests/test_vm_weight_upload_parallel.cpp)
target_include_directories(test_vm_weight_upload_parallel PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_vm_weight_upload_parallel PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_vm_weight_upload_parallel PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_vm_weight_upload_parallel COMMAND test_vm_weight_upload_parallel)
set_tests_properties(test_vm_weight_upload_parallel PROPERTIES TIMEOUT 120)
