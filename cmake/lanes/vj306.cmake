# SPDX-License-Identifier: AGPL-3.0-only
add_library(vj306_cpu STATIC core/hot_promoter.cpp core/promoter_stage.cpp core/moe_lru_sealed.cpp)
target_include_directories(vj306_cpu PUBLIC ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_compile_features(vj306_cpu PUBLIC cxx_std_17)
target_compile_options(vj306_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
target_link_libraries(vj306_cpu PUBLIC vj400_cpu Threads::Threads)
target_sources(vj_ir PRIVATE ir/promoter.cpp)
target_link_libraries(vj_ir PUBLIC vj306_cpu)
add_executable(test_autocut_promoter tests/test_autocut_promoter.cpp)
target_link_libraries(test_autocut_promoter PRIVATE vj306_cpu)
target_compile_options(test_autocut_promoter PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME test_autocut_promoter COMMAND test_autocut_promoter ${CMAKE_CURRENT_BINARY_DIR})
# This test is compute-bound: measured 11.2 s in the release tree and 163 s in the
# -fsanitize=address,undefined tree, where the same work runs roughly 15x slower. A single 90 s
# guard therefore reported a healthy sanitizer build as a TIMEOUT failure. Scale the hang guard
# with the configuration instead of loosening the release budget.
set(VJ306_PROMOTER_TIMEOUT 90)
if(CMAKE_CXX_FLAGS MATCHES "(^| )-fsanitize=")
    set(VJ306_PROMOTER_TIMEOUT 600)
endif()
set_tests_properties(test_autocut_promoter PROPERTIES TIMEOUT ${VJ306_PROMOTER_TIMEOUT})
add_executable(vj_promoter_trace tools/vj_promoter_trace.cpp)
target_link_libraries(vj_promoter_trace PRIVATE vj306_cpu)
target_compile_options(vj_promoter_trace PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME test_promoter_cli COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/test_promoter_cli.py $<TARGET_FILE:vj_promoter_trace> ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(test_promoter_cli PROPERTIES TIMEOUT 60)

# VJ-306 GPU DMA/repack hot-expert refill bridge (HotRefillBridge, injectable RepackFn/DmaCopyFn).
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/hot_refill.cpp)
vj_test(test_hot_refill)
