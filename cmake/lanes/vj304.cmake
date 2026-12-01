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
