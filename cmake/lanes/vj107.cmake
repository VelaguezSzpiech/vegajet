# SPDX-License-Identifier: AGPL-3.0-only
# Small host harness compiles the real shared queue guard without engine/models.
add_executable(test_kfd_vj107 tests/test_kfd_vj107.cpp core/kfd_runtime.cpp core/hsaco_bundle.cpp)
target_include_directories(test_kfd_vj107 PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_definitions(test_kfd_vj107 PRIVATE VEGAJET_CPU_ONLY=1)
target_compile_options(test_kfd_vj107 PRIVATE ${VJ_WARN} -Werror -UNDEBUG)
target_link_libraries(test_kfd_vj107 PRIVATE Threads::Threads)
add_test(NAME test_kfd_vj107 COMMAND test_kfd_vj107)
set_tests_properties(test_kfd_vj107 PROPERTIES TIMEOUT 30)

# Build in CPU mode too, to check the owner's harness (never register GPU ctest).
add_executable(vj107_aql_soak tests/vj107_aql_soak.cpp)
target_include_directories(vj107_aql_soak PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_options(vj107_aql_soak PRIVATE ${VJ_WARN} -Werror)
target_link_libraries(vj107_aql_soak PRIVATE vegajet_core Threads::Threads)
if(TARGET hsaco_vj_kfd_base)
    add_dependencies(vj107_aql_soak hsaco_vj_kfd_base)
endif()
