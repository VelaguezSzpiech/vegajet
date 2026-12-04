# SPDX-License-Identifier: AGPL-3.0-only
# Universal engine contract freeze: the pre-allocation support gate (format decision by tensor role
# plus refusal with the exact tensor / op / shape). CPU only; the loader and both front ends call
# choose_formats before any device allocation.
add_executable(test_universal_support
    ${PROJECT_SOURCE_DIR}/tests/test_universal_support.cpp
    ${PROJECT_SOURCE_DIR}/ops/universal_support.cpp)
target_include_directories(test_universal_support PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_universal_support PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_universal_support PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_universal_support COMMAND test_universal_support)
set_tests_properties(test_universal_support PROPERTIES TIMEOUT 120)

# Per-card power ceiling comes from hw_profile.json, not the hardcoded 150 W repo rule.
add_executable(test_tp3_power_profile ${PROJECT_SOURCE_DIR}/tests/test_tp3_power_profile.cpp)
target_include_directories(test_tp3_power_profile PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_tp3_power_profile PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_tp3_power_profile PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_tp3_power_profile COMMAND test_tp3_power_profile)
set_tests_properties(test_tp3_power_profile PROPERTIES TIMEOUT 120)

# The promoted universal VM kernel. Registered so its ISA gates run in every GPU build instead of by
# hand: vj_add_hsaco emits the code object, unbundles it, then runs vj_hsaco_gate (0 B private segment,
# per-class VGPR ceiling from ops/kernels/hsaco_gates.txt, < 24576 B per kernel) and vj_isa_scan (zero
# LDS-direct buffer loads). CPU-only builds skip it: the target needs hipcc, and no host binary consumes
# these three code objects yet.
if(NOT VEGAJET_CPU_ONLY)
    # Distinct target name on purpose: the top-level CMakeLists still registers target vj_universal_vm
    # against the STALE copy at universal_draft/ops/, so reusing that name is a duplicate-target error.
    vj_add_hsaco(vj_universal_vm_kernels ops/kernels/vj_universal_vm.hip)

    # Those two copies have already diverged: the promoted kernel carries the descriptor-validity fixes
    # (invalid attention geometry now reports through status instead of returning a silently zeroed result)
    # and the draft copy does not, so a GPU build that compiles only the draft ships the defect. Surface it
    # at configure time rather than letting two variants of one kernel drift apart unnoticed. The fix is to
    # point the top-level registration at ops/kernels/ and drop the draft copy, which belongs to the owner:
    # this lane file must not edit the top-level CMakeLists.
    file(SHA256 "${PROJECT_SOURCE_DIR}/ops/kernels/vj_universal_vm.hip" _vj_vm_promoted_sha)
    if(EXISTS "${PROJECT_SOURCE_DIR}/universal_draft/ops/vj_universal_vm.hip")
        file(SHA256 "${PROJECT_SOURCE_DIR}/universal_draft/ops/vj_universal_vm.hip" _vj_vm_draft_sha)
        if(NOT _vj_vm_draft_sha STREQUAL _vj_vm_promoted_sha)
            message(WARNING
                "universal_draft/ops/vj_universal_vm.hip differs from the promoted "
                "ops/kernels/vj_universal_vm.hip. CMakeLists.txt still registers the draft copy as target "
                "vj_universal_vm, so the shipped code object is the stale one. Repoint that registration at "
                "ops/kernels/ and delete the draft copy.")
        endif()
    endif()
endif()
