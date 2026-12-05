# SPDX-License-Identifier: AGPL-3.0-only
# Multi-architecture GGUF header checks: the flint blueprint (core/flint_blueprint.cpp, registered in
# models/model_blueprints.cpp as {"flint", {"flint"}, describe_flint}) plus the shipped dense / qwen3moe / qwen4exp /
# hy_v4_flash blueprints, over synthetic GGUF headers written by tests/test_common.hpp. CPU only, no model file, no GPU.
#
# flint_blueprint.cpp is part of vegajet_models (the registry references describe_flint), so the test links it from
# there instead of compiling its own copy.
target_sources(vegajet_models PRIVATE ${PROJECT_SOURCE_DIR}/core/flint_blueprint.cpp)

add_executable(test_multi_arch_gguf
    ${PROJECT_SOURCE_DIR}/tests/test_multi_arch_gguf.cpp
)
target_link_libraries(test_multi_arch_gguf PRIVATE vegajet_models Threads::Threads)
target_compile_options(test_multi_arch_gguf PRIVATE ${VJ_WARN})
add_test(NAME test_multi_arch_gguf COMMAND test_multi_arch_gguf)
set_tests_properties(test_multi_arch_gguf PROPERTIES TIMEOUT 120)
