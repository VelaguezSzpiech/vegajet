# SPDX-License-Identifier: AGPL-3.0-only
# Lane: packaging (VJ-217) + first-run service unit (VJ-218).
#
# Adds the install rules the package generators need, then a CPack configuration
# for the three CPU-buildable artifacts: TGZ, DEB and RPM. Everything here is
# configure-time only; nothing is packed until `cpack` is invoked, and no target
# is built by the CMake configure step.
#
# Full packaging run (needs built binaries, so it is documented, not run in the
# CPU test lane):
#   cmake -S . -B build -G Ninja -DVEGAJET_CPU_ONLY=OFF -DVEGAJET_ROCM_PATH=<rocm>
#   cmake --build build
#   cpack --config build/CPackConfig.cmake -G TGZ
#   cpack --config build/CPackConfig.cmake -G DEB
#   cpack --config build/CPackConfig.cmake -G RPM
#
# Runtime dependencies are libc / libstdc++ / libgomp only: the engine is
# ROCm-free at runtime, so HIP or ROCm must never appear in Requires/Depends.
# libdrm is not linked (the runtime reads sysfs, it never opens a DRM node), so it
# is deliberately absent even though the plan's table mentions it.
#
# The declared dependency floor (glibc 2.35 / libstdc++ from gcc 12) is only
# truthful for a binary linked against those versions: build the packages on the
# oldest supported distro (Ubuntu 22.04 / Debian 12, gcc 12). A build on a newer
# host emits GLIBC_2.38 / GLIBCXX_3.4.32 symbols and installs on Debian 12 but
# fails at startup -- .github/workflows/packaging.yml builds in ubuntu:22.04 and
# asserts the symbol floor against these versions.

option(VEGAJET_ENABLE_PACKAGING "Install rules and CPack config for deb/rpm/tgz (VJ-217)" ON)

set(VEGAJET_PACKAGING_INSTALL_RULES OFF)
if(VEGAJET_ENABLE_PACKAGING AND TARGET vegajet)
    set(VEGAJET_PACKAGING_INSTALL_RULES ON)

    # ---- install rules (the deb/rpm/tgz layout) -------------------------------------------------
    install(TARGETS vegajet RUNTIME DESTINATION bin COMPONENT runtime)
    # The source-tree unit is written for an unprivileged install (%h/.local/bin/vegajet);
    # the packaged copy must start the packaged binary, or `systemctl --user enable vegajet`
    # from a package would point at a path the package never creates.
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/packaging/systemd/vegajet.service" VJ_UNIT_SRC)
    string(REPLACE "%h/.local/bin/vegajet" "/usr/bin/vegajet" VJ_UNIT_PKG "${VJ_UNIT_SRC}")
    file(WRITE "${CMAKE_BINARY_DIR}/packaging/vegajet.service" "${VJ_UNIT_PKG}")
    install(FILES "${CMAKE_BINARY_DIR}/packaging/vegajet.service"
            DESTINATION lib/systemd/user COMPONENT runtime)
    install(FILES
                "${CMAKE_CURRENT_SOURCE_DIR}/README.md"
                "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
                "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
                "${CMAKE_CURRENT_SOURCE_DIR}/docs/ERRORS.md"
            DESTINATION share/doc/vegajet COMPONENT docs)
    install(FILES
                "${CMAKE_CURRENT_SOURCE_DIR}/release/docs/CLI_REFERENCE.md"
                "${CMAKE_CURRENT_SOURCE_DIR}/release/docs/OPERATIONS.md"
            DESTINATION share/doc/vegajet COMPONENT docs)

    # GPU builds stage the gated code objects; a CPU-only build ships none.
    if(NOT VEGAJET_CPU_ONLY)
        install(DIRECTORY "${VEGAJET_HSACO_DIR}/"
                DESTINATION share/vegajet/hsaco
                COMPONENT runtime
                FILES_MATCHING PATTERN "*.hsaco")
        # The manifest is written over the files actually staged (DESTDIR-aware), so it
        # always describes this package, not the build tree.
        if(Python3_FOUND)
            install(CODE "
                set(vj_hsaco_dir \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/share/vegajet/hsaco\")
                if(IS_DIRECTORY \"\${vj_hsaco_dir}\")
                    execute_process(
                        COMMAND \"${Python3_EXECUTABLE}\" \"${CMAKE_CURRENT_SOURCE_DIR}/tools/hsaco_manifest.py\"
                                --root \"\${vj_hsaco_dir}\"
                        RESULT_VARIABLE vj_manifest_rc)
                    if(NOT vj_manifest_rc EQUAL 0)
                        message(FATAL_ERROR \"hsaco SHA-256 manifest failed (rc=\${vj_manifest_rc})\")
                    endif()
                endif()" COMPONENT runtime)
        endif()
    endif()

    # ---- CPack metadata -------------------------------------------------------------------------
    set(CPACK_PACKAGE_NAME "vegajet")
    set(CPACK_PACKAGE_VENDOR "VegaJet contributors")
    set(CPACK_PACKAGE_CONTACT "VegaJet maintainers <maintainers@vegajet.invalid>")
    set(CPACK_PACKAGE_DESCRIPTION_SUMMARY
        "gfx906 (MI50/MI60) LLM inference engine; no ROCm at runtime")
    set(CPACK_PACKAGE_DESCRIPTION
        "VegaJet is a ROCm-free inference engine for AMD gfx906 GPUs (MI50, MI60,\n"
        "Radeon VII) that talks to /dev/kfd through raw AQL queues. The package ships\n"
        "the CLI/server, the systemd user unit and, in GPU builds, the gated .hsaco\n"
        "code objects with their SHA-256 manifest. Runtime dependencies are libc,\n"
        "libstdc++ and libgomp only.\n")
    set(CPACK_PACKAGE_HOMEPAGE_URL "https://github.com/VelaguezSzpiech/vegajet")
    set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
    set(CPACK_RESOURCE_FILE_README "${CMAKE_CURRENT_SOURCE_DIR}/README.md")
    set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
    set(CPACK_PACKAGE_VERSION_MAJOR "${PROJECT_VERSION_MAJOR}")
    set(CPACK_PACKAGE_VERSION_MINOR "${PROJECT_VERSION_MINOR}")
    set(CPACK_PACKAGE_VERSION_PATCH "${PROJECT_VERSION_PATCH}")
    set(CPACK_PACKAGE_RELEASE 1)
    set(CPACK_PACKAGING_INSTALL_PREFIX "/usr")
    set(CPACK_GENERATOR "TGZ;DEB;RPM")
    set(CPACK_OUTPUT_CONFIG_FILE "${CMAKE_BINARY_DIR}/CPackConfig.cmake")

    # TGZ (portable tarball, also the AppImage/OCI staging input)
    set(CPACK_PACKAGE_FILE_NAME "vegajet-${PROJECT_VERSION}-${CMAKE_SYSTEM_PROCESSOR}")
    set(CPACK_ARCHIVE_THREADS 1)  # reproducible byte order for the release manifest

    # DEB
    set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
    set(CPACK_DEBIAN_PACKAGE_MAINTAINER "VegaJet maintainers <maintainers@vegajet.invalid>")
    set(CPACK_DEBIAN_PACKAGE_SECTION "utils")
    set(CPACK_DEBIAN_PACKAGE_PRIORITY "optional")
    set(CPACK_DEBIAN_PACKAGE_DEPENDS "libc6 (>= 2.35), libstdc++6 (>= 12), libgomp1")

    # RPM
    set(CPACK_RPM_FILE_NAME RPM-DEFAULT)
    set(CPACK_RPM_PACKAGE_LICENSE "AGPL-3.0-only")
    set(CPACK_RPM_PACKAGE_GROUP "Applications/System")
    set(CPACK_RPM_PACKAGE_REQUIRES "glibc >= 2.35, libstdc++, libgomp")
    set(CPACK_RPM_PACKAGE_AUTOREQ OFF)

    include(CPack)
endif()

# ---- tests (CPU only: no target is built, only the generated CPack config is read) ---------------
if(Python3_FOUND)
    add_test(NAME test_packaging_hsaco_manifest
             COMMAND Python3::Interpreter -B -m unittest discover
                     -s tests/python -p "test_hsaco_manifest*.py" -v
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    add_test(NAME test_packaging_setup_wizard
             COMMAND Python3::Interpreter -B -m unittest discover
                     -s tests/python -p "test_vegajet_setup*.py" -v
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    add_test(NAME test_packaging_cpack_config
             COMMAND Python3::Interpreter -B
                     "${CMAKE_SOURCE_DIR}/tests/python/test_packaging_cpack.py"
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(test_packaging_cpack_config PROPERTIES
             ENVIRONMENT "VJ_BUILD_DIR=${CMAKE_BINARY_DIR};VJ_SOURCE_DIR=${CMAKE_SOURCE_DIR}")
endif()
