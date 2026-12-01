# SPDX-License-Identifier: AGPL-3.0-only
# VJ-305 MonoMoE host plan: weight-major (union) schedule + CPU reference executor. CPU-only slice, no HIP.
add_library(vj305_moe_persistent STATIC ${PROJECT_SOURCE_DIR}/core/moe_persistent_plan.cpp)
target_include_directories(vj305_moe_persistent PUBLIC ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_compile_features(vj305_moe_persistent PUBLIC cxx_std_17)
# -ffp-contract=off is part of the exactness contract (no FMA contraction in the reference dot products).
target_compile_options(vj305_moe_persistent PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)

add_executable(test_moe_persistent_plan ${PROJECT_SOURCE_DIR}/tests/test_moe_persistent_plan.cpp)
target_link_libraries(test_moe_persistent_plan PRIVATE vj305_moe_persistent)
target_compile_options(test_moe_persistent_plan PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)

add_test(NAME test_moe_persistent_plan COMMAND test_moe_persistent_plan)
set_tests_properties(test_moe_persistent_plan PROPERTIES TIMEOUT 60)

# VJ-305 weight-major MoE kernel (vj_moe_weight_major_f16). GPU builds only.
if(NOT VEGAJET_CPU_ONLY)
    vj_add_hsaco(vj_moe_weight_major ops/kernels/vj_moe_weight_major.hip)
endif()
