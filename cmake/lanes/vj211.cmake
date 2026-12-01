# SPDX-License-Identifier: AGPL-3.0-only
add_library(vj_userptr_staging STATIC core/transport/userptr_staging.cpp)
target_include_directories(vj_userptr_staging PUBLIC "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/include")
target_compile_features(vj_userptr_staging PUBLIC cxx_std_17)
target_compile_options(vj_userptr_staging PRIVATE -Wall -Wextra -Wpedantic -Werror)
if(VEGAJET_CPU_ONLY)
    target_compile_definitions(vj_userptr_staging PUBLIC VEGAJET_CPU_ONLY=1)
endif()
add_executable(test_userptr_staging tests/test_userptr_staging.cpp)
target_link_libraries(test_userptr_staging PRIVATE vj_userptr_staging)
target_compile_options(test_userptr_staging PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME test_userptr_staging COMMAND test_userptr_staging)
set_tests_properties(test_userptr_staging PROPERTIES TIMEOUT 30)
# Always compile the real ioctl adapter even in a CPU-only lane build.
add_custom_target(vj211_real_adapter_syntax
    COMMAND "${CMAKE_CXX_COMPILER}" -std=c++17 -Wall -Wextra -Wpedantic -Werror
            -I${PROJECT_SOURCE_DIR} -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
            ${PROJECT_SOURCE_DIR}/core/transport/userptr_staging.cpp
    COMMAND "${CMAKE_CXX_COMPILER}" -std=c++17 -Wall -Wextra -Wpedantic -Werror
            -I${PROJECT_SOURCE_DIR} -I${PROJECT_SOURCE_DIR}/include -DVJ211_RIG=1 -fsyntax-only
            ${PROJECT_SOURCE_DIR}/tests/test_userptr_staging.cpp
    VERBATIM)
if(VEGAJET_CPU_ONLY)
    # Link/run the fake suite with the real adapter compiled in, without opening
    # any device. This catches symbols hidden by the CPU-only adapter guard.
    add_executable(test_userptr_staging_real_adapter
        tests/test_userptr_staging.cpp core/transport/userptr_staging.cpp)
    target_include_directories(test_userptr_staging_real_adapter PRIVATE
        "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/include")
    target_compile_features(test_userptr_staging_real_adapter PRIVATE cxx_std_17)
    target_compile_options(test_userptr_staging_real_adapter PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME test_userptr_staging_real_adapter COMMAND test_userptr_staging_real_adapter)
    set_tests_properties(test_userptr_staging_real_adapter PROPERTIES TIMEOUT 30)
endif()
if(NOT VEGAJET_CPU_ONLY)
    add_executable(vj211_rig tests/test_userptr_staging.cpp)
    target_compile_definitions(vj211_rig PRIVATE VJ211_RIG=1)
    target_link_libraries(vj211_rig PRIVATE vj_userptr_staging vegajet_core)
    target_compile_options(vj211_rig PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
