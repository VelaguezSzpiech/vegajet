# SPDX-License-Identifier: AGPL-3.0-only
# VJ-201 native weight-plane pack writer (.vjpack v2 with per-rank NativeGroup payload maps).
# CPU only: the plan, the byte planes and the container are produced without opening a device.
# The streaming upload side is core/vjpack_upload.cpp (cmake/lanes/vj201_upload.cmake).
target_sources(vegajet_core PRIVATE core/autopack/planes.cpp core/vjpack_write.cpp)
# The row quantizers are a verbatim transcription of models/ornith/ornith_gpu.cpp:507-530 / 645-656: no
# FMA contraction, or the identity proof below would fail on an FMA-capable host.
set_source_files_properties(core/autopack/planes.cpp core/quant_repacker.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

add_executable(vj_pack_write tools/vj_pack_write.cpp)
target_link_libraries(vj_pack_write PRIVATE vegajet_core)
target_compile_options(vj_pack_write PRIVATE ${VJ_WARN} -ffp-contract=off)

# The identity proof: every writer plane is compared byte for byte against a verbatim transcription of the frozen
# runner's own upload code (models/ornith/ornith_gpu.cpp, never edited). The test re-checks the freeze hash
# (tools/oracle_freeze.sha256) itself, so it fails the day the oracle moves.
vj_test(test_vjpack_oracle_identity)
target_link_libraries(test_vjpack_oracle_identity PRIVATE vegajet_core)
target_compile_options(test_vjpack_oracle_identity PRIVATE -ffp-contract=off)
target_compile_definitions(test_vjpack_oracle_identity PRIVATE VJ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
