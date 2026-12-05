# SPDX-License-Identifier: AGPL-3.0-only
# `vegajet run --universal` / `vegajet serve --universal`: the universal VM engine attached through
# universal::open_executor with vmengine::make_factory. The wiring is cli/universal_cmd.cpp; it joins the
# `vegajet` target here so a lane can add it without editing the top-level file.
target_sources(vegajet PRIVATE ${PROJECT_SOURCE_DIR}/cli/universal_cmd.cpp)

# core/vm_engine.cpp (in vegajet_core) calls the VM token planner in core/vm_layer_program.cpp, which another lane
# puts in vegajet_models. Whatever pulls the engine into the CLI link needs the planner resolvable from the archive
# the engine sits in: static archives are scanned once, left to right, so vegajet_models (listed before
# vegajet_core) cannot satisfy a reference made from vegajet_core. The planner object therefore joins vegajet_core
# as well; an archive member is only pulled when it defines a symbol that is still undefined, so a link that already
# resolved the planner from vegajet_models keeps a single copy.
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/vm_layer_program.cpp)

# CPU-only refusal test: a synthesized GGUF the support gate admits plus a pinned hardware profile, then
# `vegajet run --universal` must report that the KFD backend refuses (no GPU runtime in a CPU-only build, or
# VJ_ALLOW_GPU unset) and exit 3. The refusal happens before any device node is opened, so ctest never touches
# /dev/kfd.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME cli_universal_refusal
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test_cli_universal.py
                --binary $<TARGET_FILE:vegajet>)
    set_tests_properties(cli_universal_refusal PROPERTIES TIMEOUT 300)
endif()
