# SPDX-License-Identifier: AGPL-3.0-only
# DFly2-B6 block drafter (core/dfly2_drafter.{hpp,cpp}, ops/kernels/vj_dfly2_hy4.hip).
#
# The drafter is opt-in at *runtime* only (VJ_DFLY2 / VJ_DFLY2_PATH, core/dfly2_drafter.cpp:env_dir()): with the
# variable unset the plan, the value arena and every dispatch of the token path are exactly what they are without
# this lane, so the object always joins the engine and never changes a default run.
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/dfly2_drafter.cpp)

# The same object twice: the CPU/QA lane links it without the code object (VJ_DFLY2 then fails at setup with "kernel
# not loaded"), and vj_dfly2_hy4.hsaco is registered in cmake/hsaco_manifest.cmake next to every other code object.
# test_dfly2_ref drives the FP32 host twin (HostModel) against the golden block the CPU reference wrote; it needs
# neither a device nor the safetensors file when VJ_DFLY2_GOLDEN is unset (the test then only checks the config parser
# and the Q8_0 row codec).
add_executable(test_dfly2_ref ${PROJECT_SOURCE_DIR}/tests/test_dfly2_ref.cpp)
target_include_directories(test_dfly2_ref PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_dfly2_ref PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_dfly2_ref PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_dfly2_ref COMMAND test_dfly2_ref)
set_tests_properties(test_dfly2_ref PROPERTIES TIMEOUT 600)
