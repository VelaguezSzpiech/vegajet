# SPDX-License-Identifier: AGPL-3.0-only
# Lane s0h: mechanical host preflight guards (core/vj_preflight_guards.hpp) and the strict
# gate upgrade (tools/vj_strict_gate.py). Registered from a lane file so the same hunk applies
# to both verified-src-v25-final and w33/src without touching their diverged CMakeLists.txt.

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_preflight_guards.cpp")
    vj_test(test_preflight_guards)
endif()

if(Python3_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_preflight_guards.py")
    add_test(NAME test_preflight_guards_py
             COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_preflight_guards.py"
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test_preflight_guards_py PROPERTIES TIMEOUT 120)
endif()

# Every GPU build writes the SHA-256 manifest next to the code objects; the runtime loader
# verifies every launch against it (core/vj_preflight_guards.hpp), not only --warm-arms.
if(NOT VEGAJET_CPU_ONLY AND Python3_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/hsaco_manifest.py"
   AND TARGET vegajet_hsacos)
    # Refuse to bless stale objects left by a different build configuration.
    set(bundle_names ${VEGAJET_HSACO_TARGETS})
    set(bundle_deps vegajet_hsacos)
    if(TARGET hsaco_vj_ling_ffn_pre_gu_w4)
        list(APPEND bundle_names hsaco_vj_ling_ffn_pre_gu_w4)
        list(APPEND bundle_deps hsaco_vj_ling_ffn_pre_gu_w4)
    endif()
    list(TRANSFORM bundle_names REPLACE "^hsaco_" "")
    list(TRANSFORM bundle_names APPEND ".hsaco")
    add_custom_target(vegajet_hsaco_manifest ALL
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/hsaco_manifest.py"
                --root "${VEGAJET_HSACO_DIR}" --expected ${bundle_names}
                --publish-receipts "${CMAKE_BINARY_DIR}/hsaco-receipts"
                --registry "${CMAKE_BINARY_DIR}/hsaco-registry.txt"
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/hsaco_manifest.py"
                --root "${VEGAJET_HSACO_DIR}" --verify --strict-extra
        DEPENDS ${bundle_deps} VERBATIM
        BYPRODUCTS "${VEGAJET_HSACO_DIR}/SHA256SUMS"
        COMMENT "Writing SHA-256 manifest for gfx906 code objects")
    # Release entry point. Keep host-only incremental builds independent of HIP.
    add_custom_target(vegajet_verified_bundle
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/hsaco_manifest.py"
                --root "${VEGAJET_HSACO_DIR}" --verify --strict-extra --expected ${bundle_names}
                --int8-host "$<TARGET_FILE:vegajet>"
        DEPENDS vegajet vegajet_hsaco_manifest VERBATIM)
endif()
