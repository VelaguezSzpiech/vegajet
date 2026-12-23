# DS41 Engram op (Gate 6 CPU parity, dispatch image, row decoder) and real-shard two-region reader parity.
# CPU only: no device, no backend; the real-shard test skips (77) when the shards/golden are absent.
add_executable(test_ds41_engram_async_stage tests/test_ds41_engram_async_stage.cpp)
target_link_libraries(test_ds41_engram_async_stage PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_engram_async_stage PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_ds41_engram_async_stage COMMAND test_ds41_engram_async_stage)
set_tests_properties(test_ds41_engram_async_stage PROPERTIES TIMEOUT 60)
vj_test(test_engram_batch_prefetch_cpu)
target_compile_options(test_engram_batch_prefetch_cpu PRIVATE -UNDEBUG)
vj_test(test_vj_ds41_engram)
target_compile_options(test_vj_ds41_engram PRIVATE -UNDEBUG -ffp-contract=off)

add_executable(test_engram_real_shards tests/test_engram_real_shards.cpp)
target_link_libraries(test_engram_real_shards PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_engram_real_shards PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_engram_real_shards
         COMMAND test_engram_real_shards "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/engram_hash_tables.bin"
                 "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/engram_real_shard_golden.dat")
set_tests_properties(test_engram_real_shards PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
