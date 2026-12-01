# SPDX-License-Identifier: AGPL-3.0-only
# CPU-only materializer; reuse the existing repacker without linking a GPU engine.
add_library(vj_pack_materialize STATIC core/autopack/materialize.cpp
    core/quant_repacker.cpp core/quant_unpackers.cpp)
target_include_directories(vj_pack_materialize PUBLIC ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(vj_pack_materialize PUBLIC vjpack)
target_compile_features(vj_pack_materialize PUBLIC cxx_std_17)
target_compile_options(vj_pack_materialize PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
add_executable(vj_pack_verify tools/pack_verify.cpp)
target_link_libraries(vj_pack_verify PRIVATE vj_pack_materialize)
target_compile_options(vj_pack_verify PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(test_pack_materialize tests/test_pack_materialize.cpp)
target_link_libraries(test_pack_materialize PRIVATE vj_pack_materialize vj_placement)
target_link_options(test_pack_materialize PRIVATE -Wl,--wrap=mmap)
add_dependencies(test_pack_materialize vj_pack_verify)
target_compile_options(test_pack_materialize PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME test_pack_materialize COMMAND test_pack_materialize $<TARGET_FILE:vj_pack_verify>)
set_tests_properties(test_pack_materialize PROPERTIES TIMEOUT 60)
