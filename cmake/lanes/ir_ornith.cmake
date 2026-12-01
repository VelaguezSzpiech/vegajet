# SPDX-License-Identifier: AGPL-3.0-only
# CPU capture ABI adapter; no frozen oracle or GPU runtime dependency.
add_library(vj_ir_ornith STATIC ir/ornith_capture.cpp core/q4_dot8_repack.cpp)
target_link_libraries(vj_ir_ornith PUBLIC vj_ir_lower)
target_compile_options(vj_ir_ornith PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
target_link_libraries(vj_ir_replay PRIVATE vj_ir_ornith)
add_executable(vj_ir_ornith_planes_test ir/tests/test_ornith_planes.cpp)
target_link_libraries(vj_ir_ornith_planes_test PRIVATE vj_ir_ornith)
target_compile_options(vj_ir_ornith_planes_test PRIVATE ${VJ_WARN} -Werror)
add_test(NAME vj_ir_ornith_planes COMMAND vj_ir_ornith_planes_test
    ${CMAKE_CURRENT_BINARY_DIR}/ornith-plane-fixture)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME vj_ir_ornith_capture COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/ir/tests/test_ornith_capture.py $<TARGET_FILE:vj_ir_replay>)
set_tests_properties(vj_ir_ornith_capture PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77 ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")
