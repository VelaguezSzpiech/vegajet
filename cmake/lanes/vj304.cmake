# SPDX-License-Identifier: AGPL-3.0-only
# VJ-304: VJQ3_DOT8 / VJQ2_DOT8 CPU formats (encoder, decoder, reference dot), the quality gate and the
# AutoPack sub-4-bit fallback. CPU only: the gfx906 kernels already build in the default (non CPU-only) tree.
add_executable(vj_test_sub4_quality tests/test_sub4_quality.cpp)
target_link_libraries(vj_test_sub4_quality PRIVATE vegajet_core)
target_compile_options(vj_test_sub4_quality PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME vj_test_sub4_quality_cpu COMMAND vj_test_sub4_quality)
set_tests_properties(vj_test_sub4_quality_cpu PROPERTIES TIMEOUT 120)

# The CLI half needs the plan adapter, exactly as tests/test_autopack_placement.cpp does.
add_executable(vj_test_sub4_autopack tests/test_sub4_autopack.cpp cli/reference_plan.cpp)
target_link_libraries(vj_test_sub4_autopack PRIVATE vj_placement vegajet_core vj_gpu_family)
target_compile_options(vj_test_sub4_autopack PRIVATE ${VJ_WARN} -UNDEBUG)
target_include_directories(vj_test_sub4_autopack PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
add_test(NAME vj_test_sub4_autopack_cpu COMMAND vj_test_sub4_autopack)
set_tests_properties(vj_test_sub4_autopack_cpu PROPERTIES TIMEOUT 120)

add_executable(test_sub4_pack tests/test_sub4_pack.cpp)
target_link_libraries(test_sub4_pack PRIVATE vj_pack_materialize vj_placement)
target_compile_options(test_sub4_pack PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
add_dependencies(test_sub4_pack vegajet vj_pack_verify)
add_test(NAME test_sub4_pack COMMAND test_sub4_pack $<TARGET_FILE:vegajet> $<TARGET_FILE:vj_pack_verify>)
set_tests_properties(test_sub4_pack PROPERTIES TIMEOUT 120)

# VJ-304 wave64 sub4 DOT8 GEMV kernels (vj_sub4_q3_dot8_gemv / vj_sub4_q2_dot8_gemv). GPU builds only; vj_add_hsaco()
# is defined by the top-level CMakeLists.txt before the lane files are included.
if(NOT VEGAJET_CPU_ONLY)
    vj_add_hsaco(vj_sub4_dot8_gemv ops/kernels/vj_sub4_dot8_gemv.hip)
endif()
