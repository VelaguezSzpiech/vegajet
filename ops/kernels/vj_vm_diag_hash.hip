// SPDX-License-Identifier: AGPL-3.0-only
// Diagnostic-only device digest for VJ_VM_RING_HASH.
//
// One 1-workgroup, 64-thread pass folds a device buffer into a single 64-bit word, so a benchmark can record a
// per-layer / per-op fingerprint in VRAM and read it back ONCE at the end of the run. The point is the absence of
// host traffic: a host readback per launch drains the AQL queue and serialises the ranks, which is exactly what
// hides the cross-run nondeterminism this instrument exists to localise.
//
// The fold must be order independent, or two bit-identical runs could produce different digests. Each lane walks the
// buffer strided (lane, lane + 64, ...) with its own FNV-1a state; the per-lane words are then summed into the
// destination by two 32-bit integer atomicAdd, and integer addition is commutative and associative, so the result
// depends only on the bytes hashed -- never on which lane or CU finished first. No LDS, no scratch, no host sync.
//
// This kernel is not part of vj_universal_vm.hsaco and never runs unless VJ_VM_RING_HASH names an output directory.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr unsigned long long kFnvOffset = 0xcbf29ce484222325ull;
constexpr unsigned long long kFnvPrime = 0x100000001b3ull;
constexpr unsigned long long kGolden = 0x9e3779b97f4a7c15ull;

}  // namespace

extern "C" __global__ void vj_vm_diag_hash_kernel(const unsigned int* src, unsigned long long* out,
                                                  unsigned long long n_u32) {
    const unsigned lane = threadIdx.x;
    // A per-lane start value keeps two buffers that differ only by a permutation (or a zero run) from colliding.
    unsigned long long h = kFnvOffset ^ (static_cast<unsigned long long>(lane + 1u) * kGolden);
    for (unsigned long long i = lane; i < n_u32; i += 64ull) {
        h ^= static_cast<unsigned long long>(src[i]);
        h *= kFnvPrime;
        h ^= h >> 29;  // fold the high half back in: FNV alone is weak on the top of the low word
    }
    unsigned* o = reinterpret_cast<unsigned*>(out);
    atomicAdd(o + 0u, static_cast<unsigned>(h));
    atomicAdd(o + 1u, static_cast<unsigned>(h >> 32));
}
