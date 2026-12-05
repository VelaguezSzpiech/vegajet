# SPDX-License-Identifier: AGPL-3.0-only
# Compile-only GPU parity harness for the eight gfx906 entry points in ops/kernels/vj_sub4_dot8.hip
# (vj_sub4_q{2,3}_gem{v,m} and their _xor twins). It opens /dev/kfd and refuses to start unless
# VJ_ALLOW_GPU=1, so it is never registered with add_test(): it exists to be built, not to be run by CI.
if(NOT VEGAJET_CPU_ONLY)
    add_executable(vj_sub4_parity tools/vj_sub4_parity.cpp)
    target_link_libraries(vj_sub4_parity PRIVATE vegajet_core Threads::Threads)
    target_include_directories(vj_sub4_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(vj_sub4_parity PRIVATE ${VJ_WARN} -Werror)
    # Kernel symbols come from the gated code object, so never build the harness against a stale hsaco.
    add_dependencies(vj_sub4_parity hsaco_vj_sub4_dot8 hsaco_vj_kfd_base)
endif()
