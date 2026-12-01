# SPDX-License-Identifier: AGPL-3.0-only
# Lane: vj309 (Vulkan compute backend + dense decoder IR correctness baseline).
# Default OFF: the KFD build is unchanged and never sees this code.
#
# SPIR-V is embedded only when glslc or glslangValidator exists at configure time; without one the
# backend still compiles and reports "no SPIR-V embedded", so the tests skip instead of failing.
option(VEGAJET_VULKAN "Build the Vulkan compute backend (dlopen loader, optional SPIR-V at build time)" OFF)

# The CLI reaches the backend through this object library whether or not the lane is built, so the two
# configurations differ by the source list and one definition, not by a CMake target name. It always
# has one source: the CLI-facing registers (which report "not built" when the lane is off).
add_library(vj_vk_kernels OBJECT ${PROJECT_SOURCE_DIR}/core/vk_ops.cpp)
set_target_properties(vj_vk_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(vj_vk_kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
                                                "${CMAKE_CURRENT_SOURCE_DIR}/include"
                                                PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(vj_vk_kernels PRIVATE ${VJ_WARN})
# Threads only: every Vulkan entry point comes through dlopen in vk_api.cpp, so a host without the
# loader still links and reports "unavailable" rather than failing to start.
target_link_libraries(vj_vk_kernels PRIVATE Threads::Threads)
# The CLI links this object library in both configurations (cli/main.cpp): with the lane off it is the
# "not built" registers, with the lane on the CLI carries the kernels itself -- `vegajet vk-smoke` and
# `bench --backend vulkan --op` need no separate binary.
target_link_libraries(vegajet PRIVATE vj_vk_kernels)

# VJ_VK_DEVICE selection is pure logic and needs no loader, ICD or GPU, so it is built and tested in
# every configuration of this repo (VEGAJET_VULKAN=OFF included). The rig enumerates an NVIDIA display
# card before its MI50s, and that ordering must stay testable where no RADV driver exists.
add_executable(test_vk_device_select "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vk_device_select.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/vk_device_select.cpp")
target_include_directories(test_vk_device_select PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
                               "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(test_vk_device_select PRIVATE ${VJ_WARN} -Werror -UNDEBUG)
add_test(NAME test_vk_device_select COMMAND test_vk_device_select)
set_tests_properties(test_vk_device_select PROPERTIES TIMEOUT 60)

if(VEGAJET_VULKAN)
    set(VJ_VK_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/vk_shaders")
    set(VJ_VK_SHADERS gemv_f32 gemv_q8_0 rmsnorm_f32 swiglu softmax
        elementwise embed rope attention kv_append gemv_q4)
    set(VJ_VK_SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/vk_shaders")
    set(VJ_VK_SPV_FILES "")
    set(VJ_VK_GLSL_NAME "")

    find_program(VJ_VK_GLSL_COMPILER NAMES glslc glslangValidator)
    if(VJ_VK_GLSL_COMPILER)
        get_filename_component(VJ_VK_GLSL_NAME "${VJ_VK_GLSL_COMPILER}" NAME)
        file(MAKE_DIRECTORY "${VJ_VK_SPV_DIR}")
        foreach(shader IN LISTS VJ_VK_SHADERS)
            set(spv "${VJ_VK_SPV_DIR}/${shader}.spv")
            if(VJ_VK_GLSL_NAME STREQUAL "glslc")
                add_custom_command(OUTPUT "${spv}"
                    COMMAND "${VJ_VK_GLSL_COMPILER}" --target-env=vulkan1.2 -O -o "${spv}"
                            "${VJ_VK_SHADER_DIR}/${shader}.comp"
                    DEPENDS "${VJ_VK_SHADER_DIR}/${shader}.comp"
                    COMMENT "glslc: ${shader}.comp -> ${shader}.spv")
            else()
                add_custom_command(OUTPUT "${spv}"
                    COMMAND "${VJ_VK_GLSL_COMPILER}" -V --target-env vulkan1.2 -o "${spv}"
                            "${VJ_VK_SHADER_DIR}/${shader}.comp"
                    DEPENDS "${VJ_VK_SHADER_DIR}/${shader}.comp"
                    COMMENT "glslangValidator: ${shader}.comp -> ${shader}.spv")
            endif()
            list(APPEND VJ_VK_SPV_FILES "${spv}")
        endforeach()
        message(STATUS "VEGAJET_VULKAN: SPIR-V via ${VJ_VK_GLSL_NAME} (${VJ_VK_GLSL_COMPILER})")
    else()
        message(STATUS "VEGAJET_VULKAN: no glslc/glslangValidator; the backend builds without SPIR-V "
                       "and its tests skip")
    endif()

    set(VJ_VK_GEN_HEADER "${CMAKE_CURRENT_BINARY_DIR}/vk_spirv_gen.h")
    set(VJ_VK_EMBED_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/cmake/embed_spirv.cmake")
    if(VJ_VK_SPV_FILES)
        add_custom_command(OUTPUT "${VJ_VK_GEN_HEADER}"
            COMMAND ${CMAKE_COMMAND} -DSPV_DIR=${VJ_VK_SPV_DIR} -DOUT=${VJ_VK_GEN_HEADER}
                    -DTOOL=${VJ_VK_GLSL_NAME} -P ${VJ_VK_EMBED_SCRIPT}
            DEPENDS ${VJ_VK_SPV_FILES} "${VJ_VK_EMBED_SCRIPT}"
            COMMENT "Embedding Vulkan SPIR-V into vk_spirv_gen.h")
    else()
        add_custom_command(OUTPUT "${VJ_VK_GEN_HEADER}"
            COMMAND ${CMAKE_COMMAND} -DSPV_DIR= -DOUT=${VJ_VK_GEN_HEADER} -DTOOL= -P ${VJ_VK_EMBED_SCRIPT}
            DEPENDS "${VJ_VK_EMBED_SCRIPT}"
            COMMENT "Writing vk_spirv_gen.h without SPIR-V")
    endif()
    add_custom_target(vj_vk_embed DEPENDS "${VJ_VK_GEN_HEADER}")

    add_library(vj_vk STATIC
        "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/vk_api.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/vk_backend.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/vk_device_select.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/vk_executor.cpp")
    add_dependencies(vj_vk vj_vk_embed)
    target_include_directories(vj_vk PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
                               PRIVATE "${CMAKE_CURRENT_BINARY_DIR}"
                                       "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(vj_vk PRIVATE ${VJ_WARN})
    target_link_libraries(vj_vk PRIVATE ${CMAKE_DL_LIBS} Threads::Threads PUBLIC vj_ir)

    # The same sources through the object library the CLI always links, so `vegajet vk-smoke` and
    # `bench --backend vulkan --op` need no separate binary. vj_vk above stays the tests' library.
    target_sources(vj_vk_kernels PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/vk_api.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/vk_backend.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/vk_device_select.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/vk_executor.cpp")
    add_dependencies(vj_vk_kernels vj_vk_embed)
    target_compile_definitions(vj_vk_kernels PUBLIC VEGAJET_VULKAN=1 VEGAJET_VULKAN_DETECT=1)

    # Oracle test: every kernel against the ir/cpu.cpp reference; returns 77 (CTest SKIP) when the
    # machine has no Vulkan device or the build embedded no SPIR-V.
    add_executable(test_vk_ops "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vk_ops.cpp")
    target_link_libraries(test_vk_ops PRIVATE vj_vk)
    if(TARGET vj_ir)
        target_link_libraries(test_vk_ops PRIVATE vj_ir)
    endif()
    target_include_directories(test_vk_ops PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
                                     "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_vk_ops PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
    add_test(NAME test_vk_ops COMMAND test_vk_ops)
    set_tests_properties(test_vk_ops PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)

    add_executable(test_vk_dense "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vk_dense.cpp")
    target_link_libraries(test_vk_dense PRIVATE vj_vk)
    target_compile_options(test_vk_dense PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
    add_test(NAME test_vk_dense COMMAND test_vk_dense)
    set_tests_properties(test_vk_dense PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)

    # VJ-309 Vulkan model runner: lowers a model file via vj_ir_gguf and executes prefill +
    # KV-cached greedy decode on vj_vk without touching vegajet_core (no duplicate symbols).
    add_library(vj_vk_model_runner STATIC
        "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/vk_model_runner.cpp")
    target_include_directories(vj_vk_model_runner PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
                               PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(vj_vk_model_runner PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
    target_link_libraries(vj_vk_model_runner PUBLIC vj_vk vj_ir_gguf)

    if(TARGET vj_ir_run)
        target_link_libraries(vj_ir_run PRIVATE vj_vk_model_runner)
        target_compile_definitions(vj_ir_run PRIVATE VEGAJET_VULKAN=1)
    endif()

    add_executable(test_vk_model_runner "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vk_model_runner.cpp")
    target_link_libraries(test_vk_model_runner PRIVATE vj_vk_model_runner)
    target_compile_options(test_vk_model_runner PRIVATE ${VJ_WARN} -Werror -UNDEBUG -ffp-contract=off)
    add_test(NAME test_vk_model_runner COMMAND test_vk_model_runner)
    set_tests_properties(test_vk_model_runner PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)

    add_test(NAME test_vk_no_icd COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vk_no_icd.py"
        "$<TARGET_FILE:test_vk_ops>" "$<TARGET_FILE:test_vk_dense>" "$<TARGET_FILE:test_vk_model_runner>")
    set_tests_properties(test_vk_no_icd PROPERTIES TIMEOUT 60)

    find_program(VJ_PWSH NAMES pwsh)
    if(VJ_PWSH)
        add_test(NAME test_vk_windows_qualification_records
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vj310_script.py"
                "${VJ_PWSH}" "${CMAKE_CURRENT_SOURCE_DIR}/ops/rig_jobs/VJ-310.ps1" "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(test_vk_windows_qualification_records PROPERTIES TIMEOUT 120)
    endif()

    # spirv-val gate: every module must validate for the Vulkan 1.2 target.
    find_program(VJ_VK_SPIRV_VAL NAMES spirv-val)
    if (VJ_VK_SPIRV_VAL AND VJ_VK_SPV_FILES)
        foreach(shader IN LISTS VJ_VK_SHADERS)
            add_test(NAME test_vk_spirv_val_${shader}
                     COMMAND "${VJ_VK_SPIRV_VAL}" --target-env vulkan1.2 "${VJ_VK_SPV_DIR}/${shader}.spv")
            set_tests_properties(test_vk_spirv_val_${shader} PROPERTIES TIMEOUT 60)
        endforeach()
    endif()

    # `vegajet vk-smoke` / `vegajet bench --backend vulkan --op <REGISTER>`: the CLI entry point to the
    # same kernels. The test validates arguments and drives one register; a mismatch fails it.
    add_test(NAME test_vk_cli_smoke COMMAND vegajet vk-smoke --repeat 2)
    set_tests_properties(test_vk_cli_smoke PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
endif()
