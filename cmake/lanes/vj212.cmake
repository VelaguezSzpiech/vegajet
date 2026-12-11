# SPDX-License-Identifier: AGPL-3.0-only
# VJ-212 lane: build the .hsaco code objects with an upstream llvm.org clang, without any
# ROCm installation (no hipcc, no ROCm runtime, no AMD device bitcode), and audit them with
# the same zero-private-segment / VGPR-ceiling / ISA rules the ROCm build gates on.
#
#   cmake -S . -B build/hsaco-gfx906 -G Ninja -DVEGAJET_CPU_ONLY=ON \
#         -DVEGAJET_HSACO_ONLY=ON -DVEGAJET_GFX_ARCH=gfx906
#   cmake --build build/hsaco-gfx906 --target hsaco_upstream          # compile + unbundle
#   cmake --build build/hsaco-gfx906 --target hsaco_upstream_audit    # blocking gate vs the pin
#
# The kernel source list is read from the vj_add_hsaco() calls in the top-level CMakeLists.txt,
# so a new kernel can never be silently missing from this job; kernels that upstream clang
# cannot compile are listed in VJ212_UPSTREAM_BLOCKED with their reason.
#
# The audit gate compares against ops/hsaco_upstream_baseline.json, the measured findings of
# the qualified clang (private-segment bytes + failed rules per kernel, per arch). A new
# finding, growth, or a changed code-object count fails; an improvement only prints. Run
# tools/hsaco_audit.py without --baseline for the strict zero-finding view.
option(VEGAJET_HSACO_ONLY "Build .hsaco code objects with upstream clang; no ROCm installation" OFF)

# Shape checks for this path run in every CPU build: a stale blocker list, a broken audit
# guard or a shim that no longer compiles a trivial kernel must fail the normal suite. The
# smoke compile skips (not passes) when no upstream toolchain is installed.
add_test(NAME test_hsaco_upstream COMMAND Python3::Interpreter
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hsaco_upstream.py")
# The TheRock 7.12 pin (ops/hsaco_therock_baseline.json) that MANUAL_RUN's VJ-212 step gates on:
# synthetic regressions must fail and the pinned set must pass, with no GPU and no code objects.
# When build/gpu-gfx906/hsaco exists the audit also runs on that build and the pin must match it.
add_test(NAME test_hsaco_therock COMMAND Python3::Interpreter
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hsaco_therock.py")

if(NOT VEGAJET_HSACO_ONLY)
    return()
endif()
if(NOT VEGAJET_CPU_ONLY)
    message(FATAL_ERROR "VEGAJET_HSACO_ONLY=ON requires VEGAJET_CPU_ONLY=ON "
                        "(this path must not use hipcc or the ROCm device libraries)")
endif()
if(NOT VEGAJET_GFX_ARCH MATCHES "^gfx9(06|08)$")
    message(FATAL_ERROR "VEGAJET_HSACO_ONLY supports gfx906/gfx908, not '${VEGAJET_GFX_ARCH}'")
endif()

# Upstream toolchain. Any llvm.org clang >= 18 can target amdgcn; 21.1.8 is the qualified
# version (see docs/archive/plan/TECH_HARDWARE.md, VJ-212).
find_program(VJ212_CLANG NAMES clang-22 clang-21 clang-20 clang-19 clang-18 clang REQUIRED
             DOC "Upstream clang used to build the code objects")
# Follow the /usr/bin/clang-21 -> /usr/lib/llvm-21/bin/clang-21 symlink so the sibling
# clang-offload-bundler / llvm-objdump of the same install are found (Debian packages only
# symlink the compiler itself into /usr/bin).
get_filename_component(VJ212_CLANG_REAL "${VJ212_CLANG}" REALPATH)
get_filename_component(VJ212_CLANG_DIR "${VJ212_CLANG_REAL}" DIRECTORY)
find_program(VJ212_BUNDLER NAMES clang-offload-bundler HINTS "${VJ212_CLANG_DIR}" REQUIRED)
find_program(VJ212_LLVM_OBJDUMP NAMES llvm-objdump HINTS "${VJ212_CLANG_DIR}" REQUIRED)
find_program(VJ212_LLVM_READOBJ NAMES llvm-readobj HINTS "${VJ212_CLANG_DIR}" REQUIRED)
find_program(VJ212_PYTHON3 python3 REQUIRED)

execute_process(COMMAND "${VJ212_CLANG}" --version OUTPUT_VARIABLE VJ212_CLANG_VERSION
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" VJ212_CLANG_SEMVER "${VJ212_CLANG_VERSION}")
string(REGEX MATCH "^[0-9]+" VJ212_CLANG_MAJOR "${VJ212_CLANG_SEMVER}")
if(NOT VJ212_CLANG_MAJOR OR VJ212_CLANG_MAJOR LESS 19)
    message(FATAL_ERROR "${VJ212_CLANG} is too old (${VJ212_CLANG_VERSION}); the AMDGPU "
                        "builtins this path uses need clang >= 19, 21.1.8 is qualified")
endif()
execute_process(COMMAND "${VJ212_CLANG}" -print-targets OUTPUT_VARIABLE VJ212_CLANG_TARGETS
                ERROR_QUIET)
if(NOT VJ212_CLANG_TARGETS MATCHES "amdgcn")
    message(FATAL_ERROR "${VJ212_CLANG} cannot target amdgcn: ${VJ212_CLANG_VERSION}")
endif()

set(VJ212_SHIM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/hip_shim")
set(VJ212_SHIM_HEADERS "${VJ212_SHIM_DIR}/include/hip/hip_runtime.h"
                       "${VJ212_SHIM_DIR}/include/hip/hip_fp16.h")
set(VJ212_OUT_DIR "${CMAKE_BINARY_DIR}/hsaco/${VEGAJET_GFX_ARCH}")
file(MAKE_DIRECTORY "${VJ212_OUT_DIR}")

# Targets upstream clang 21.1.8 cannot compile. Empty until a target is measured as blocked;
# the reason is asserted by tests/test_hsaco_upstream.py against this comment block.
set(VJ212_UPSTREAM_BLOCKED
    # vj_ornith_super / _x / _l: `asm volatile("" : "+s"(sh_tile))` on a value clang 21 cannot
    #   prove uniform -> "illegal VGPR to SGPR copy" in the backend.
    # vj_flash_decode_splitkv: hand-written `buffer_load_dwordx4 %0, %1, %2` MUBUF with an "s"
    #   constraint on a lane-varying uint4 descriptor -> clang emits v[..] for %2 and the
    #   assembler rejects the operand.
    vj_ornith_super vj_ornith_super_x vj_ornith_super_l vj_flash_decode_splitkv)

# Read the kernel list from the top-level vj_add_hsaco(<name> <src> [flags...]) calls.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt" VJ212_CMAKE_TEXT)
# Lanes may register kernels too (vj_add_hsaco in cmake/lanes/*.cmake, e.g. VJ-304/305); scan them as well so a lane
# kernel can never be silently missing from the upstream job.
file(GLOB VJ212_LANE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/cmake/lanes/*.cmake")
foreach(_vj212_lane IN LISTS VJ212_LANE_FILES)
    file(READ "${_vj212_lane}" _vj212_lane_text)
    string(REGEX REPLACE "#[^\n]*" "" _vj212_lane_text "${_vj212_lane_text}")
    string(APPEND VJ212_CMAKE_TEXT "\n${_vj212_lane_text}")
endforeach()
string(REGEX MATCHALL "vj_add_hsaco\\([^)]*\\)" VJ212_CALLS "${VJ212_CMAKE_TEXT}")
if(NOT VJ212_CALLS)
    message(FATAL_ERROR "no vj_add_hsaco() call found in CMakeLists.txt")
endif()

# Shared kernel headers are not tracked individually: any header change under ops/ or core/
# triggers a rebuild of the whole set.
file(GLOB VJ212_KERNEL_HEADERS CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/*.hiph" "${CMAKE_CURRENT_SOURCE_DIR}/ops/*.hpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/core/*.hpp")

set(VJ212_OBJECTS "")
set(VJ212_NAMES "")
set(VJ212_SKIPPED "")
foreach(vj212_call IN LISTS VJ212_CALLS)
    string(REGEX REPLACE "^vj_add_hsaco\\(" "" vj212_body "${vj212_call}")
    string(REGEX REPLACE "\\)$" "" vj212_body "${vj212_body}")
    separate_arguments(vj212_args UNIX_COMMAND "${vj212_body}")
    list(GET vj212_args 0 vj212_name)
    list(GET vj212_args 1 vj212_src)
    list(REMOVE_AT vj212_args 0 1)
    if(vj212_name IN_LIST VJ212_UPSTREAM_BLOCKED)
        list(APPEND VJ212_SKIPPED "${vj212_name}")
        continue()
    endif()
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${vj212_src}")
        list(APPEND VJ212_SKIPPED "${vj212_name} (missing ${vj212_src})")
        continue()
    endif()
    set(vj212_bundle "${VJ212_OUT_DIR}/${vj212_name}.bundle")
    set(vj212_hsaco "${VJ212_OUT_DIR}/${vj212_name}.hsaco")
    add_custom_command(
        OUTPUT "${vj212_hsaco}"
        COMMAND "${VJ212_CLANG}" -x hip --offload-arch=${VEGAJET_GFX_ARCH} --cuda-device-only
                -nogpulib -O3 -Wno-pragma-once-outside-header
                "--rocm-path=${VJ212_SHIM_DIR}" -I "${VJ212_SHIM_DIR}/include"
                -I "${CMAKE_CURRENT_SOURCE_DIR}"
                -o "${vj212_bundle}" "${CMAKE_CURRENT_SOURCE_DIR}/${vj212_src}"
                ${vj212_args}
        COMMAND "${VJ212_BUNDLER}" --type=o
                "--targets=hipv4-amdgcn-amd-amdhsa--${VEGAJET_GFX_ARCH}"
                "--input=${vj212_bundle}" "--output=${vj212_hsaco}" --unbundle
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${vj212_src}" ${VJ212_SHIM_HEADERS}
                ${VJ212_KERNEL_HEADERS}
        COMMENT "Building upstream-clang ${VEGAJET_GFX_ARCH} code object ${vj212_name}.hsaco"
        VERBATIM)
    add_custom_target(upstream_${vj212_name} DEPENDS "${vj212_hsaco}")
    list(APPEND VJ212_OBJECTS "${vj212_hsaco}")
    list(APPEND VJ212_NAMES "${vj212_name}")
endforeach()

add_custom_target(hsaco_upstream DEPENDS ${VJ212_OBJECTS})

# The same rules as the ROCm build (private_segment_fixed_size == 0 for every kernel, the
# per-class VGPR ceiling from ops/kernels/hsaco_gates.txt, entry code < 24576 B, Wave64,
# gate-manifest completeness, ISA scan), applied to the measured pin so the job is blocking
# today: any new finding, any growth beyond the pinned bytes, or a changed code-object count
# fails. Exits non-zero with a REGRESSION line per finding.
add_custom_target(hsaco_upstream_audit
    COMMAND "${VJ212_PYTHON3}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/hsaco_audit.py"
            --objdump "${VJ212_LLVM_OBJDUMP}" --readobj "${VJ212_LLVM_READOBJ}"
            --manifest "${VJ_GATE_MANIFEST}" --arch ${VEGAJET_GFX_ARCH}
            --baseline "${CMAKE_CURRENT_SOURCE_DIR}/ops/hsaco_upstream_baseline.json"
            --json "${VJ212_OUT_DIR}/audit-${VEGAJET_GFX_ARCH}.json"
            "${VJ212_OUT_DIR}"
    DEPENDS hsaco_upstream
    COMMENT "Gating ${VEGAJET_GFX_ARCH} code objects against the pinned upstream-clang findings"
    USES_TERMINAL VERBATIM)

list(LENGTH VJ212_NAMES vj212_built)
list(LENGTH VJ212_SKIPPED vj212_skipped)

# The explicit list the job compiles, written next to the objects so CI, the nightly archive
# and a reviewer can read which targets this arch built and which were skipped.
string(REPLACE ";" "\n" vj212_targets_text "${VJ212_NAMES}")
string(REPLACE ";" " " vj212_skipped_text "${VJ212_SKIPPED}")
file(WRITE "${VJ212_OUT_DIR}/targets.txt"
     "# VJ-212 upstream-clang targets (${VEGAJET_GFX_ARCH}): ${vj212_built} built, "
     "${vj212_skipped} skipped\n# skipped: ${vj212_skipped_text}\n${vj212_targets_text}\n")
message(STATUS "VJ-212 upstream hsaco: ${VJ212_CLANG_VERSION}")
message(STATUS "VJ-212 upstream hsaco: ${vj212_built} targets for ${VEGAJET_GFX_ARCH} in "
               "${VJ212_OUT_DIR}")
if(vj212_skipped)
    message(STATUS "VJ-212 upstream hsaco: skipped ${vj212_skipped}")
endif()
