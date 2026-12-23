// SPDX-License-Identifier: AGPL-3.0-only
// The two hy_v4_flash flags on the CPU interpreter: ActMulF32 + SwigluClamp (ggml_swiglu_clamp, limit = eps) and
// PagedKvStore + F32Cache (FP32 planes, the indexer's [value | gate] rows), against direct formulas.
#include "core/vm_interp.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace vm = vegajet::vm;
namespace vmi = vegajet::vminterp;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what, const std::string& detail = {}) {
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
    if (!ok) ++g_fail;
}
struct Arena {
    vmi::Memory mem;
    uint64_t next = 0x100000;
    uint64_t put(const void* p, size_t n) {
        const uint64_t va = next;
        next += (n + 4095) / 4096 * 4096 + 4096;
        auto* dst = mem.add_region(va, std::max<size_t>(n, 1));
        if (n) std::memcpy(dst, p, n);
        return va;
    }
    uint64_t zeros(size_t n) {
        std::vector<uint8_t> z(n, 0);
        return put(z.data(), n);
    }
};
}  // namespace

int main() {
    {  // SwigluClamp
        const uint32_t n = 64;
        std::vector<float> a(n), b(n);
        for (uint32_t i = 0; i < n; ++i) a[i] = -16.0f + 0.5f * i, b[i] = 15.0f - 0.47f * i;
        for (bool clamp : {false, true}) {
            Arena A;
            vm::VjVmOpDesc op{};
            op.opcode = vm::ActMulF32;
            op.ptr0 = A.put(a.data(), n * 4);
            op.ptr1 = A.put(b.data(), n * 4);
            op.ptr2 = A.zeros(n * 4);
            op.rows = 1;
            op.cols = n;
            op.eps = 10.0f;
            op.flags = clamp ? vm::SwigluClamp : 0u;
            std::string why;
            const bool ok = vmi::run_op(A.mem, op, &why);
            const float* y = A.mem.ptr<float>(op.ptr2, n);
            double md = 0;
            for (uint32_t i = 0; i < n; ++i) {
                const float g = clamp ? std::min(a[i], 10.0f) : a[i];
                const float u = clamp ? std::max(-10.0f, std::min(b[i], 10.0f)) : b[i];
                md = std::max(md, double(std::fabs(y[i] - vegajet::vmmath::silu(g) * u)));
            }
            check(ok && md == 0.0, std::string("ActMulF32 ") + (clamp ? "+ SwigluClamp(10)" : "unclamped") + " equals the formula",
                  why + " max |d| " + std::to_string(md));
        }
    }
    {  // F32Cache: two planes of unequal width at position 5, nothing else written
        const uint32_t dim = 128, vdim = 128, ctx = 8, pos = 5;
        std::vector<float> k(dim), v(vdim);
        for (uint32_t i = 0; i < dim; ++i) k[i] = 0.1f * i - 3.0f, v[i] = 1.0f / (1.0f + i);
        Arena A;
        const uint32_t table = 0;
        vm::KvStoreDesc s{};
        s.k = A.put(k.data(), dim * 4);
        s.v = A.put(v.data(), vdim * 4);
        s.k_cache = A.zeros(size_t(ctx) * dim * 4);
        s.v_cache = A.zeros(size_t(ctx) * vdim * 4);
        s.page_table = A.put(&table, 4);
        s.position = pos;
        s.page_tokens = ctx;
        s.pages = 1;
        s.heads = 1;
        s.dim = dim;
        s.v_dim = vdim;
        vm::VjVmOpDesc op{};
        op.opcode = vm::PagedKvStore;
        op.flags = vm::F32Cache;
        op.ptr0 = A.put(&s, sizeof s);
        std::string why;
        const bool ok = vmi::run_op(A.mem, op, &why);
        const float* kc = A.mem.ptr<float>(s.k_cache, size_t(ctx) * dim);
        const float* vc = A.mem.ptr<float>(s.v_cache, size_t(ctx) * vdim);
        size_t bad = 0;
        for (uint32_t t = 0; t < ctx; ++t)
            for (uint32_t i = 0; i < dim; ++i) {
                bad += kc[t * dim + i] != (t == pos ? k[i] : 0.0f);
                bad += vc[t * vdim + i] != (t == pos ? v[i] : 0.0f);
            }
        check(ok && bad == 0, "PagedKvStore + F32Cache copies the FP32 rows to position 5 only",
              why + " " + std::to_string(bad) + " differing values");
    }
    if (g_fail) {
        std::printf("test_vm_flags_hy4: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_vm_flags_hy4: all checks passed\n");
    return 0;
}
