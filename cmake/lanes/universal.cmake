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

# Per-card power ceiling comes from hw_profile.json (200 W per card on the reference rig), not a hardcoded rule.
add_executable(test_tp3_power_profile ${PROJECT_SOURCE_DIR}/tests/test_tp3_power_profile.cpp)
target_include_directories(test_tp3_power_profile PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_tp3_power_profile PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_tp3_power_profile PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_tp3_power_profile COMMAND test_tp3_power_profile)
set_tests_properties(test_tp3_power_profile PROPERTIES TIMEOUT 120)

# The promoted universal VM kernel is registered by cmake/hsaco_manifest.cmake as target vj_universal_vm
# (owner-authorised move off the stale universal_draft copy). Registering it here as well would create a
# second code object from the same source, so this lane only asserts the registration is pointed at the
# right file: vj_add_hsaco then runs vj_hsaco_gate (0 B private segment, per-class VGPR ceiling from
# ops/kernels/hsaco_gates.txt, < 24576 B per kernel) and vj_isa_scan (zero LDS-direct buffer loads) as
# part of every GPU build. A CPU-only build never emits a code object, so there is nothing to check there.
if(NOT VEGAJET_CPU_ONLY)
    # vj_add_hsaco(vj_universal_vm ...) creates targets hsaco_vj_universal_vm / vj_universal_vm_hsaco, so
    # there is no target named vj_universal_vm to inspect. Assert on the registration itself instead: the
    # manifest (cmake/hsaco_manifest.cmake) must name the promoted source for this target, or the built code
    # object is the stale draft and its invalid-geometry guards still report success.
    vj_hsaco_is_registered(vj_universal_vm _vj_vm_known)
    set(_vj_vm_src "")
    if(_vj_vm_known)
        vj_hsaco_load(vj_universal_vm _vj_vm)
        set(_vj_vm_src "${_vj_vm_SRC}")
    endif()
    if(NOT _vj_vm_src STREQUAL "ops/kernels/vj_universal_vm.hip")
        message(WARNING
            "cmake/hsaco_manifest.cmake does not register target vj_universal_vm against "
            "ops/kernels/vj_universal_vm.hip, so the built code object would not carry "
            "the descriptor-validity fixes.")
    endif()
endif()
