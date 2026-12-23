// SPDX-License-Identifier: AGPL-3.0-only
// Host-only driver: compile one real bench into this TU, then exercise only its
// pre-device case selection and the same shape serialization used by the timed path.
#define main bench_gpu_main
#ifdef VJ_TEST_VM_OPS_FILTER
#include "tests/bench_op_vm_ops.cpp"
#elif defined(VJ_TEST_MOE_IQ_FILTER)
#include "tests/bench_op_moe_iq.cpp"
#else
#include "tests/bench_op_latent_attn.cpp"
#endif
#undef main

#ifdef VJ_TEST_VM_OPS_FILTER
// VM fixtures retain deferred builders, which reference the arena allocator.
// Host preflight must not materialize any fixture or allocate device memory.
uint64_t vegajet::kfd::KfdArena::alloc(uint64_t, uint64_t) {
    throw std::logic_error("unexpected arena allocation during host preflight");
}
#endif

int main(int argc, char** argv) try {
#ifdef VJ_TEST_VM_OPS_FILTER
    for (const auto& selected : selected_cases(argc, argv))
        std::cout << vm_case_json(selected.name, selected.kernel) << '\n';
#elif defined(VJ_TEST_MOE_IQ_FILTER)
    for (const auto& selected : selected_iq_shapes(argc, argv))
        std::cout << iq_shape_json(selected) << '\n';
#else
    for (const auto& selected : selected_shapes(argc, argv))
        std::cout << latent_shape_json(selected) << '\n';
#endif
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 4; }
