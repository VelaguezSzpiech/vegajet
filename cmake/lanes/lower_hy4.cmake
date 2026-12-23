# SPDX-License-Identifier: AGPL-3.0-only
# Annotated hy_v4_flash token-plan lowering (core/vm_lower_hy4.hpp).
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/vm_lower_hy4.cpp)

# hy_v4_flash tiny-model parity on the CPU against llama.cpp (opt-in: VJ_HY4_TINY / VJ_HY4_TINY_GOLDEN, else SKIP 77).
add_executable(test_interp_hy4_tiny
    ${PROJECT_SOURCE_DIR}/tests/test_interp_hy4_tiny.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_backend.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_qwen4exp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_hy4.cpp)
target_include_directories(test_interp_hy4_tiny PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_interp_hy4_tiny PRIVATE vegajet_models vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_interp_hy4_tiny PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_interp_hy4_tiny COMMAND test_interp_hy4_tiny)
set_tests_properties(test_interp_hy4_tiny PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
