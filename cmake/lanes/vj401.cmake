# SPDX-License-Identifier: AGPL-3.0-only
# Lane: vj401 (RoCEv2 stage link behind an injectable verbs interface). CPU only: the tests run on
# an in-process fake verbs backend, the dlopen path is exercised against whatever libibverbs the
# host has, and nothing here needs rdma-core headers or a NIC to build.
add_library(vj401_roce STATIC
    ${PROJECT_SOURCE_DIR}/core/transport/verbs.cpp
    ${PROJECT_SOURCE_DIR}/core/transport/roce_transport.cpp
    ${PROJECT_SOURCE_DIR}/core/error_catalog.cpp)
target_include_directories(vj401_roce PUBLIC ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_compile_features(vj401_roce PUBLIC cxx_std_17)
target_compile_options(vj401_roce PRIVATE ${VJ_WARN} -Werror)
# dlopen(libibverbs.so.1) at run time; no link-time dependency on rdma-core.
target_link_libraries(vj401_roce PUBLIC vj_pp Threads::Threads ${CMAKE_DL_LIBS})

add_executable(test_transport_roce ${PROJECT_SOURCE_DIR}/tests/test_transport_roce.cpp)
target_link_libraries(test_transport_roce PRIVATE vj401_roce)
target_compile_options(test_transport_roce PRIVATE ${VJ_WARN} -Werror)
add_test(NAME test_transport_roce COMMAND test_transport_roce)
set_tests_properties(test_transport_roce PROPERTIES TIMEOUT 300)

# Two-node allreduce driver: `--fake` proves it on this box, the rig job measures the 6 us gate.
add_executable(vj_roce_ar_bench ${PROJECT_SOURCE_DIR}/tools/vj_roce_ar_bench.cpp)
target_link_libraries(vj_roce_ar_bench PRIVATE vj401_roce)
target_compile_options(vj_roce_ar_bench PRIVATE ${VJ_WARN} -Werror)
