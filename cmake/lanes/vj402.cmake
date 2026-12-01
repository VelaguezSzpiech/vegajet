# SPDX-License-Identifier: AGPL-3.0-only
# Lane: vj402 (disaggregated prefill/decode: role split, 48 B kv_ship manifest, KV page shipping over the VJ-311
# framed link into the decode node's radix cache). CPU only: no GPU, no ROCm.
add_library(vj_kvship STATIC ${PROJECT_SOURCE_DIR}/core/kv_ship.cpp)
target_include_directories(vj_kvship PUBLIC ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_compile_features(vj_kvship PUBLIC cxx_std_17)
target_compile_options(vj_kvship PRIVATE ${VJ_WARN})
target_link_libraries(vj_kvship PUBLIC vj_pp vegajet_core Threads::Threads)

vj_test(test_kv_ship)
vj_test(test_scheduler_remote)
target_link_libraries(test_kv_ship PRIVATE vj_kvship)
target_link_libraries(test_scheduler_remote PRIVATE vj_kvship)

set_tests_properties(test_kv_ship test_scheduler_remote PROPERTIES TIMEOUT 300)
