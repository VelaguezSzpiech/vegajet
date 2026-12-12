// SPDX-License-Identifier: AGPL-3.0-only
// Tier 1 operator bench for the standalone expert-indexed VJ_IQ_PACKED GEMVs (ops/kernels/vj_vm_moe_iq.hip).
// Shapes follow a latent MoE rank slice: k selected experts out of a resident pool, rows x cols per expert, gate/up
// sharing one x and down reading x per expert. The oracle replays the reference lane schedule on the host -- lane l
// accumulates fmaf(w, x[k], acc) for k = l, l + 64, ..., then the xor-butterfly wave sum -- with weights from the
// same vmm::iq_weight decoder, so a match is bit-exact against the per-element kernel, not a tolerance.
#include "tests/bench_op_common.hpp"
#include "tests/bench_op_shape_filter.hpp"
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"
#include <array>
#include <cmath>
#include <random>

namespace {
using namespace vjbench;
using vegajet::kfd::Device;
using vegajet::kfd::LoadedKernel;
namespace vm = vegajet::vm;
namespace vmm = vegajet::vmmath;
struct Kernarg { uint64_t program; uint32_t num_ops, cache_policy; uint64_t status; };
static_assert(sizeof(Kernarg) == 24);
constexpr uint32_t kWorkgroups = 240;

struct IqShape {
    uint32_t type, k, rows, cols;
    bool split;
    uint32_t experts = 32;
    uint64_t stride() const { return split ? uint64_t(cols) * 4 : 0; }
};

std::string iq_shape_json(const IqShape& s) {
    return "{\"type\":" + std::to_string(s.type) + ",\"k\":" + std::to_string(s.k) +
           ",\"rows\":" + std::to_string(s.rows) + ",\"cols\":" + std::to_string(s.cols) +
           ",\"experts\":" + std::to_string(s.experts) + ",\"x_stride\":" + std::to_string(s.stride()) +
           ",\"split_x\":" + shape_bool(s.split) + "}";
}

std::vector<IqShape> selected_iq_shapes(int argc, char** argv) {
    const auto filter = ShapeFilter::parse(argc, argv, {"type", "k", "rows", "cols", "experts", "split_x", "x_stride"});
    check(argc == 2 || filter.size() == 7, "incomplete IQ --shape");
    std::vector<IqShape> result;
    // Extra pool geometries are opt-in: the historical six-sample median is unchanged.
    constexpr IqShape cases[] = {{16, 16, 512, 1536, false}, {16, 16, 512, 1536, true}, {16, 8, 37, 768, true},
                                 {22, 16, 512, 1536, false}, {22, 16, 512, 1536, true}, {22, 8, 37, 768, true},
                                 {16, 16, 512, 1536, false, 512}, {22, 16, 1536, 512, true, 512}};
    for (const auto& s : cases) {
        if (argc == 2 && s.experts != 32) continue;
        if (filter.matches({{"type", std::to_string(s.type)}, {"k", std::to_string(s.k)},
                            {"rows", std::to_string(s.rows)}, {"cols", std::to_string(s.cols)},
                            {"experts", std::to_string(s.experts)}, {"split_x", shape_bool(s.split)},
                            {"x_stride", std::to_string(s.stride())}})) result.push_back(s);
    }
    require_matching_shape(!result.empty());
    check(argc == 2 || result.size() == 1, "ambiguous IQ --shape");
    return result;
}

uint16_t fp16(float v) {  // finite positive scales only: 2^-10 .. 2^-6 keeps every product finite
    uint32_t b; std::memcpy(&b, &v, 4);
    return static_cast<uint16_t>(((((b >> 23) & 0xff) - 112) << 10) | ((b >> 13) & 0x3ff));
}

void run_shape(Device& dev, const LoadedKernel& kern, const IqShape& shape, double peak, Summary& summary,
               bool correctness_only = false) {
    const auto [type, k, rows, cols, split_x, pool] = shape;
    vmm::IqDims D{};
    check(vmm::iq_dims(type, D) && cols % D.block_elems == 0, "unsupported IQ shape");
    const uint32_t nb = cols / D.block_elems;
    std::mt19937 rng(type * 7919u + rows * 31u + k);
    std::vector<uint8_t> disk(uint64_t(pool) * rows * nb * D.block_bytes);
    for (auto& b : disk) b = static_cast<uint8_t>(rng());
    for (uint64_t blk = 0; blk < uint64_t(pool) * rows * nb; ++blk) {  // d (fp16 at block offset 0) finite
        const uint16_t d = fp16(std::ldexp(1.0f + float(rng() % 1024) / 1024.0f, -10 + int(rng() % 4)));
        std::memcpy(&disk[blk * D.block_bytes], &d, 2);
    }
    const auto packed = vegajet::quant::repack_to_vj_iq(static_cast<vegajet::quant::DiskQuantType>(type), disk.data(),
                                                       pool * rows, cols);
    const uint64_t stride[3] = {packed.scale_plane.size() / pool, packed.sign_plane.size() / pool,
                                packed.index_plane.size() / pool};
    std::vector<uint32_t> ids(k);
    // Odd steps are coprime to either power-of-two pool. Span the larger pool, not just its first rows.
    const uint32_t step = pool == 32 ? 7u : 37u;
    for (uint32_t j = 0; j < k; ++j) ids[j] = (j * step + 3u) % pool;
    std::vector<float> x(uint64_t(split_x ? k : 1) * cols);
    for (auto& v : x) v = float(int(rng() % 2001) - 1000) / 1000.0f;

    auto& a = dev.vram_arena(0);
    a.reset();
    const auto plane = [&](const std::vector<uint8_t>& p) { return p.empty() ? 0ull : a.alloc(p.size()); };
    vm::IqGemvDesc g{plane(packed.scale_plane), plane(packed.sign_plane), plane(packed.index_plane),
                     a.alloc(x.size() * 4), a.alloc(uint64_t(k) * rows * 4), rows, cols, type, 0};
    vm::VjExpertIqGemvDesc e{};
    e.ids = a.alloc(k * 4); e.scale_stride = stride[0]; e.sign_stride = stride[1]; e.index_stride = stride[2];
    e.x_stride = split_x ? uint64_t(cols) * 4 : 0; e.k = k; e.experts = pool;
    const uint64_t gva = a.alloc(sizeof g), eva = a.alloc(sizeof e), status = a.alloc(4);
    vm::VjVmOpDesc op{};
    op.opcode = vm::GemvIqPacked; op.flags = vm::ExpertIndexed; op.rows = rows; op.cols = cols; op.ptr0 = gva; op.ptr1 = eva;
    const uint64_t prog = a.alloc(sizeof op);
    if (!packed.scale_plane.empty()) put(dev, 0, g.scale_plane, packed.scale_plane);
    if (!packed.sign_plane.empty()) put(dev, 0, g.sign_plane, packed.sign_plane);
    put(dev, 0, g.index_plane, packed.index_plane);
    put(dev, 0, g.x, x); put(dev, 0, e.ids, ids);
    put(dev, 0, gva, std::vector<vm::IqGemvDesc>{g}); put(dev, 0, eva, std::vector<vm::VjExpertIqGemvDesc>{e});
    put(dev, 0, prog, std::vector<vm::VjVmOpDesc>{op});
    const Kernarg ka{prog, 1u, 0u, status};

    const auto poison = [&] {
        put(dev, 0, g.y, std::vector<float>(uint64_t(k) * rows, std::numeric_limits<float>::quiet_NaN()));
        put(dev, 0, status, std::vector<uint32_t>{0u});
    };
    const auto read = [&] {
        auto out = get<float>(dev, 0, g.y, uint64_t(k) * rows);
        const uint32_t st = get<uint32_t>(dev, 0, status, 1)[0];
        out.push_back(st ? std::numeric_limits<float>::quiet_NaN() : 0.0f);  // a refusal can never match
        return out;
    };
    const auto oracle = [&] {
        std::vector<float> out;
        out.reserve(uint64_t(k) * rows + 1);
        for (uint32_t j = 0; j < k; ++j) {
            const vmm::IqBlocks B{{packed.scale_plane.data() + ids[j] * stride[0],
                                   packed.sign_plane.empty() ? nullptr : packed.sign_plane.data() + ids[j] * stride[1],
                                   packed.index_plane.data() + ids[j] * stride[2]}, type, D};
            const float* xj = x.data() + (split_x ? uint64_t(j) * cols : 0);
            for (uint32_t r = 0; r < rows; ++r) {
                std::array<float, 64> lane{};
                for (uint32_t l = 0; l < 64; ++l)
                    for (uint32_t c = l; c < cols; c += 64)
                        lane[l] = std::fma(vmm::iq_weight(B, type, uint64_t(r) * nb + c / D.block_elems,
                                                          c % D.block_elems), xj[c], lane[l]);
                for (uint32_t m = 32; m; m >>= 1) {  // __shfl_xor butterfly, every lane updated from the old values
                    std::array<float, 64> next{};
                    for (uint32_t l = 0; l < 64; ++l) next[l] = lane[l] + lane[l ^ m];
                    lane = next;
                }
                out.push_back(lane[0]);
            }
        }
        out.push_back(0.0f);
        return out;
    };
    const auto same = [](float o, float r) { uint32_t a, b; std::memcpy(&a, &o, 4); std::memcpy(&b, &r, 4); return a == b; };
    const auto enqueue = [&] {
        check(dev.enqueue_kernel(0, kern, kWorkgroups * 256, 1, 1, 256, 1, 1, &ka, sizeof ka) && dev.submit_batch(0),
              "moe_iq submit failed");
    };
    const auto wait = [&] { check(dev.wait_idle(0), "moe_iq wait failed"); };
    auto result = verify(poison, [&] { enqueue(); wait(); }, read,
                         [&] { x[1] = -x[1] - 0.5f; put(dev, 0, g.x, x); }, oracle, same);
    if (correctness_only) {
        summary.flags.combine(result);
        return;
    }
    const auto expected = oracle();
    const double us = measure(poison, enqueue, wait, [&] {
        const auto out = read();
        return std::equal(out.begin(), out.end(), expected.begin(), expected.end(), same);
    }, result);
    summary.flags.combine(result);
    const uint64_t bytes = (stride[0] + stride[1] + stride[2]) * k + x.size() * 4 + uint64_t(k) * rows * 4;
    summary.sample(iq_shape_json(shape), us, bytes, peak);
}
}  // namespace

int main(int argc, char** argv) try {
    const auto shapes = selected_iq_shapes(argc, argv);
    const auto dir = code_path(argc - (argc == 3), argv);
    Device dev;
    std::string why;
    check(dev.init(0.5, 16, &why), why);
    const auto path = dir + "/vj_vm_moe_iq.hsaco";
    load(dev, dir + "/vj_kfd_base.hsaco", 0);
    load(dev, path, 0);
    Summary summary;
    const double peak = peak_gbs(dev.devices().at(0));
    for (const auto& s : shapes) {
        const std::string name = "vj_vm_moe_iq_" + std::to_string(s.type);
        const auto& kern = kernel(dev, 0, path, name, summary);
        run_shape(dev, kern, s, peak, summary);
        // 7 * 37 leaves three active waves. Never add it to the six timed fixtures.
        if (argc == 2 && s.k == 8) run_shape(dev, kern, {s.type, 7, 37, 768, true}, peak, summary, true);
    }
    return summary.print("moe_iq");
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 4; }
