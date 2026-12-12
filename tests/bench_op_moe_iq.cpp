// SPDX-License-Identifier: AGPL-3.0-only
// Tier 1 operator bench for the standalone expert-indexed VJ_IQ_PACKED GEMVs (ops/kernels/vj_vm_moe_iq.hip).
// Shapes follow a latent MoE rank slice: k selected experts out of a resident pool, rows x cols per expert, gate/up
// sharing one x and down reading x per expert. The oracle replays the reference lane schedule on the host -- lane l
// accumulates fmaf(w, x[k], acc) for k = l, l + 64, ..., then the xor-butterfly wave sum -- with weights from the
// same vmm::iq_weight decoder, so a match is bit-exact against the per-element kernel, not a tolerance.
// --paired-control is a separate synthetic gate/up baseline, not a --shape sample or a fused launch.
#include "tests/bench_op_common.hpp"
#include "tests/bench_op_shape_filter.hpp"
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"
#include <array>
#include <cmath>
#include <limits>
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

float iq_wave_row(const vmm::IqBlocks& b, uint32_t cols, uint32_t row, const float* x) {
    const uint32_t elems = b.D.block_elems;
    const uint64_t first = uint64_t(row) * (cols / elems);
    std::array<float, 64> lane{};
    for (uint32_t l = 0; l < lane.size(); ++l)
        for (uint32_t c = l; c < cols; c += 64)
            lane[l] = std::fma(vmm::iq_weight(b, b.type, first + c / elems, c % elems), x[c], lane[l]);
    // The chunked device path reads c + lane + 64*i in increasing c, too.
    // Snapshot each XOR stage as the device shuffle does; do not sum serially.
    for (uint32_t mask = 32; mask; mask >>= 1) {
        const auto prev = lane;
        for (uint32_t l = 0; l < lane.size(); ++l) lane[l] = prev[l] + prev[l ^ mask];
    }
    return lane[0];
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
            for (uint32_t r = 0; r < rows; ++r) out.push_back(iq_wave_row(B, cols, r, xj));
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

using PairOutput = std::array<std::vector<float>, 2>;
using PlaneStrides = std::array<uint64_t, 3>;

// For valid inputs only. Invalid device IDs must reach both kernels unmodified;
// their independent refusal statuses and untouched outputs are checked separately.
std::vector<float> iq_shared_reference(const IqShape& s, const vmm::IqDims& d,
                                       const vegajet::quant::PackedVjIq& p, const PlaneStrides& stride,
                                       const std::vector<uint32_t>& ids, const std::vector<float>& x) {
    check(!s.split && x.size() == s.cols && ids.size() == s.k &&
          std::all_of(ids.begin(), ids.end(), [&](uint32_t id) { return id < s.experts; }),
          "invalid paired oracle input");
    std::vector<float> out;
    out.reserve(uint64_t(s.k) * s.rows);
    for (const uint64_t id : ids) {
        const vmm::IqBlocks b{{p.scale_plane.data() + id * stride[0], p.sign_plane.data() + id * stride[1],
                              p.index_plane.data() + id * stride[2]}, s.type, d};
        for (uint32_t r = 0; r < s.rows; ++r) out.push_back(iq_wave_row(b, s.cols, r, x.data()));
    }
    return out;
}

std::vector<float> iq_split_reference(const IqShape& s, const vmm::IqDims& d,
                                      const vegajet::quant::PackedVjIq& w, const PlaneStrides& stride,
                                      const std::vector<uint32_t>& ids, const std::vector<float>& x, size_t pitch) {
    std::vector<float> out;
    out.reserve(uint64_t(s.k) * s.rows);
    for (size_t j = 0; j < ids.size(); ++j) {
        const uint64_t id = ids[j];
        const vmm::IqBlocks b{{w.scale_plane.data() + id * stride[0], w.sign_plane.data() + id * stride[1],
                              w.index_plane.data() + id * stride[2]}, s.type, d};
        for (uint32_t r = 0; r < s.rows; ++r) out.push_back(iq_wave_row(b, s.cols, r, x.data() + j * pitch));
    }
    return out;
}

constexpr std::string_view kPairMode = "--paired-control";
constexpr IqShape kPairShape{16, 16, 512, 1536, false, 512};  // Synthetic weights/IDs; shared-x rank geometry.

void run_paired_control(Device& dev, const LoadedKernel& kern, double peak, Summary& summary) {
    const auto& s = kPairShape;
    vmm::IqDims d{};
    check(vmm::iq_dims(s.type, d) && s.cols % d.block_elems == 0, "unsupported IQ pair geometry");
    auto& a = dev.vram_arena(0);
    a.reset();
    std::mt19937 rng(71023u);
    std::vector<float> x(s.cols);
    for (auto& v : x) v = float(int(rng() % 2001u) - 1000) / 1000.0f;
    std::vector<uint32_t> ids(s.k);
    for (uint32_t j = 0; j < s.k; ++j) ids[j] = (s.experts - 1u + 37u * j) % s.experts;
    const auto shared_x = a.alloc(x.size() * sizeof(float));
    const auto shared_ids = a.alloc(ids.size() * sizeof(uint32_t));
    vm::VjExpertIqGemvDesc e{};
    e.ids = shared_ids; e.k = s.k; e.experts = s.experts;  // zero x_stride: same x for both projections
    const auto eva = a.alloc(sizeof e);

    std::array<vegajet::quant::PackedVjIq, 2> weights;
    std::array<uint64_t, 2> y{};
    std::array<Kernarg, 2> args{};
    PlaneStrides stride{};
    const auto n = uint64_t(s.k) * s.rows;
    for (size_t p = 0; p < weights.size(); ++p) {
        const uint64_t blocks = uint64_t(s.experts) * s.rows * (s.cols / d.block_elems);
        std::vector<uint8_t> disk(blocks * d.block_bytes);
        for (auto& b : disk) b = static_cast<uint8_t>(rng());
        for (uint64_t blk = 0; blk < blocks; ++blk) {
            const uint16_t scale = static_cast<uint16_t>(0x1400u | (rng() & 1023u));
            std::memcpy(&disk[blk * d.block_bytes], &scale, sizeof scale);
        }
        auto& w = weights[p];
        w = vegajet::quant::repack_to_vj_iq(static_cast<vegajet::quant::DiskQuantType>(s.type), disk.data(),
                                           s.experts * s.rows, s.cols);
        const PlaneStrides got{w.scale_plane.size() / s.experts, w.sign_plane.size() / s.experts,
                               w.index_plane.size() / s.experts};
        for (size_t i = 0; i < got.size(); ++i)
            check(got[i] == uint64_t(s.rows) * (s.cols / d.block_elems) * d.plane_bytes[i] && got[i],
                  "paired plane stride mismatch");
        if (p == 0) stride = got;
        check(got == stride, "incompatible paired plane strides");
        const auto upload_plane = [&](const std::vector<uint8_t>& plane) {
            const auto va = a.alloc(plane.size());
            put(dev, 0, va, plane);
            return va;
        };
        y[p] = a.alloc(n * sizeof(float));
        const vm::IqGemvDesc g{upload_plane(w.scale_plane), upload_plane(w.sign_plane), upload_plane(w.index_plane),
                               shared_x, y[p], s.rows, s.cols, s.type, 0};
        const auto gva = a.alloc(sizeof g);
        put(dev, 0, gva, std::vector<vm::IqGemvDesc>{g});
        vm::VjVmOpDesc op{};
        op.opcode = vm::GemvIqPacked; op.flags = vm::ExpertIndexed; op.rows = s.rows; op.cols = s.cols;
        op.ptr0 = gva; op.ptr1 = eva;
        const auto prog = a.alloc(sizeof op);
        put(dev, 0, prog, std::vector<vm::VjVmOpDesc>{op});
        args[p] = {prog, 1u, 0u, a.alloc(sizeof(uint32_t))};
    }
    e.scale_stride = stride[0]; e.sign_stride = stride[1]; e.index_stride = stride[2];
    put(dev, 0, eva, std::vector<vm::VjExpertIqGemvDesc>{e});
    const auto upload_inputs = [&] { put(dev, 0, shared_x, x); put(dev, 0, shared_ids, ids); };
    const std::vector<float> sentinel(n, std::numeric_limits<float>::quiet_NaN());
    const auto poison = [&] {
        for (size_t p = 0; p < y.size(); ++p) {
            put(dev, 0, y[p], sentinel);
            put(dev, 0, args[p].status, std::vector<uint32_t>{0u});
        }
    };
    const auto enqueue = [&] {
        // Two real AQL dispatch packets, one doorbell, no host wait between the kernels.
        for (const auto& ka : args)
            check(dev.enqueue_kernel(0, kern, kWorkgroups * 256, 1, 1, 256, 1, 1, &ka, sizeof ka),
                  "paired moe_iq enqueue failed");
        check(dev.submit_batch(0), "paired moe_iq submit failed");
    };
    const auto wait = [&] { check(dev.wait_idle(0), "paired moe_iq wait failed"); };
    const auto expected = [&] {
        return PairOutput{iq_shared_reference(s, d, weights[0], stride, ids, x),
                          iq_shared_reference(s, d, weights[1], stride, ids, x)};
    };
    const auto matches = [&](const PairOutput& out, uint32_t status) {
        bool ok = same_bits(get<float>(dev, 0, shared_x, x.size()), x);
        ok &= same_bits(get<uint32_t>(dev, 0, shared_ids, ids.size()), ids);
        for (size_t p = 0; p < y.size(); ++p) {
            ok &= get<uint32_t>(dev, 0, args[p].status, 1)[0] == status;
            ok &= same_bits(get<float>(dev, 0, y[p], n), out[p]);
        }
        return ok;
    };
    const auto replay = [&] { poison(); enqueue(); wait(); };
    const auto valid_replay = [&] {
        upload_inputs();
        const auto out = expected();
        check(!same_bits(out[0], out[1]), "paired fixture cannot distinguish gate from up");
        replay();
        summary.flags.oracle_ok &= matches(out, 0u);
        return out;
    };
    const auto initial_ids = ids;
    const auto initial = valid_replay();
    replay();
    summary.flags.determinism_ok &= matches(initial, 0u);

    std::reverse(ids.begin(), ids.end());
    const auto reordered = valid_replay();
    summary.flags.staleness_ok &= !same_bits(initial[0], reordered[0]) && !same_bits(initial[1], reordered[1]);
    ids.back() = ids.front();  // Duplicate IDs are legal: distinct slots, same expert and shared x.
    valid_replay();
    const PairOutput unwritten{sentinel, sentinel};
    for (size_t bad : {size_t(0), ids.size() - 1}) {
        ids = initial_ids;
        ids[bad] = s.experts;
        upload_inputs();  // No host validation or clamping of the actual u32 device ID buffer.
        replay();
        summary.flags.oracle_ok &= matches(unwritten, 1u);
    }
    ids = initial_ids;
    x[1] = -x[1] - 0.5f;
    const auto timing_ref = valid_replay();
    summary.flags.staleness_ok &= !same_bits(initial[0], timing_ref[0]) && !same_bits(initial[1], timing_ref[1]);
    const auto us = measure(poison, enqueue, wait, [&] { return matches(timing_ref, 0u); }, summary.flags);
    // Logical operand bytes, not measured HBM traffic; each launch reads the shared activation.
    const uint64_t bytes = 2 * ((stride[0] + stride[1] + stride[2]) * s.k + (x.size() + n) * sizeof(float));
    auto json = iq_shape_json(s);
    json.pop_back();
    json += ",\"device_dispatches\":2,\"batch_submits\":1,\"shared_x_bytes\":" +
            std::to_string(x.size() * sizeof(float)) + ",\"synthetic\":true}";
    summary.sample(json, us, bytes, peak);
}

// Standalone behavior for incompatible or empty projections. No fusion or selection path is involved.
void check_paired_standalone(Device& dev, const LoadedKernel& kern, Flags& flags) {
    constexpr uint32_t type = kPairShape.type, cols = 256, max_rows = 3, pool = 4, padding = 64;
    struct Case {
        const char* name;
        uint32_t rows[2], cols[2];
        bool pad_up = false;
    };
    constexpr Case cases[] = {
        {"split-stride", {3, 3}, {cols, cols}, true},
        {"unequal-rows", {3, 2}, {cols, cols}},
        {"gate-zero-rows", {0, 3}, {cols, cols}},
        {"up-zero-rows", {3, 0}, {cols, cols}},
        {"both-zero-rows", {0, 0}, {cols, cols}},
        {"gate-zero-cols", {3, 3}, {0, cols}},
        {"up-zero-cols", {3, 3}, {cols, 0}},
        {"both-zero-cols", {3, 3}, {0, 0}},
    };
    const std::vector<uint32_t> ids{3, 0, 3};  // Repeated expert: slots 0 and 2 must still read different x.
    const auto k = static_cast<uint32_t>(ids.size());
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> poison(k * max_rows + 2, nan);  // Include a guard on each side of the payload.
    vmm::IqDims d{};
    check(vmm::iq_dims(type, d) && d.block_elems == cols, "unsupported standalone IQ pair geometry");
    auto& a = dev.vram_arena(0);
    const auto upload = [&](const auto& data) {
        const auto va = a.alloc(data.size() * sizeof(data[0]));
        put(dev, 0, va, data);
        return va;
    };
    for (const auto& c : cases) {
        a.reset();
        PairOutput expected{poison, poison};
        std::array<uint64_t, 2> y{};
        std::array<Kernarg, 2> args{};
        for (size_t p = 0; p < args.size(); ++p) {
            const uint32_t r = c.rows[p], ncols = c.cols[p];
            y[p] = upload(poison);
            vm::IqGemvDesc g{0, 0, 0, 0, y[p] + sizeof(float), r, ncols, type, 0};
            vm::VjExpertIqGemvDesc e{};
            e.k = k; e.experts = pool;
            // Empty operations must be successful no-ops even without mapped operands.
            if (r && ncols) {
                const size_t pitch = cols + (c.pad_up && p == 1 ? padding : 0);
                std::vector<float> x(k * (cols + padding), nan);
                for (uint32_t j = 0; j < k; ++j) {
                    auto slot = x.begin() + j * pitch;
                    std::fill_n(slot, cols, 0.0f);
                    slot[j + p] = (p == 0 ? 1.0f : -1.0f) * float(j + 1);
                }
                // One block per row; finite, distinct scales and legal zero index/sign metadata.
                std::vector<uint8_t> disk(pool * r * d.block_bytes);
                for (uint32_t b = 0; b < pool * r; ++b) {
                    const uint16_t scale = static_cast<uint16_t>(0x1400u + 32u * (b + 16u * p));
                    std::memcpy(&disk[b * d.block_bytes], &scale, sizeof scale);
                }
                const auto w = vegajet::quant::repack_to_vj_iq(static_cast<vegajet::quant::DiskQuantType>(type),
                                                              disk.data(), pool * r, ncols);
                const PlaneStrides stride{w.scale_plane.size() / pool, w.sign_plane.size() / pool,
                                          w.index_plane.size() / pool};
                g.scale_plane = upload(w.scale_plane); g.sign_plane = upload(w.sign_plane);
                g.index_plane = upload(w.index_plane); g.x = upload(x);
                e.ids = upload(ids); e.x_stride = pitch * sizeof(float);
                e.scale_stride = stride[0]; e.sign_stride = stride[1]; e.index_stride = stride[2];
                const auto out = iq_split_reference({type, k, r, ncols, true, pool}, d, w, stride, ids, x, pitch);
                std::copy(out.begin(), out.end(), expected[p].begin() + 1);
            }
            vm::VjVmOpDesc op{};
            op.opcode = vm::GemvIqPacked; op.flags = vm::ExpertIndexed; op.rows = r; op.cols = ncols;
            op.ptr0 = upload(std::vector<vm::IqGemvDesc>{g});
            op.ptr1 = upload(std::vector<vm::VjExpertIqGemvDesc>{e});
            args[p] = {upload(std::vector<vm::VjVmOpDesc>{op}), 1u, 0u, upload(std::vector<uint32_t>{0u})};
        }
        for (const auto& ka : args)
            check(dev.enqueue_kernel(0, kern, kWorkgroups * 256, 1, 1, 256, 1, 1, &ka, sizeof ka),
                  "standalone paired moe_iq enqueue failed");
        check(dev.submit_batch(0) && dev.wait_idle(0), "standalone paired moe_iq submit/wait failed");
        for (size_t p = 0; p < args.size(); ++p) {
            const auto status = get<uint32_t>(dev, 0, args[p].status, 1)[0];
            const bool output_ok = same_bits(get<float>(dev, 0, y[p], poison.size()), expected[p]);
            flags.oracle_ok &= status == 0u && output_ok;
            if (status != 0u || !output_ok)
                std::cerr << "standalone pair " << c.name << ' ' << (p == 0 ? "gate" : "up")
                          << ": status=" << status << " output_ok=" << output_ok << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv) try {
    const bool paired = argc == 3 && argv[2] == kPairMode;
    if (paired) (void)ShapeFilter::parse(2, argv, {});  // Same HSACO-directory validation as the single mode.
    const auto shapes = paired ? std::vector<IqShape>{} : selected_iq_shapes(argc, argv);
    const auto dir = code_path(argc - (argc == 3), argv);
    Device dev;
    std::string why;
    check(dev.prepare_compute(0.5, 16, &why), why);
    const auto path = dir + "/vj_vm_moe_iq.hsaco";
    load(dev, dir + "/vj_kfd_base.hsaco", 0);
    load(dev, path, 0);
    check(dev.activate_compute_ranks(1, &why), why);
    Summary summary;
    const double peak = peak_gbs(dev.devices().at(0));
    if (paired) {
        const std::string name = "vj_vm_moe_iq_" + std::to_string(kPairShape.type);
        const auto& kern = kernel(dev, 0, path, name, summary);
        run_paired_control(dev, kern, peak, summary);
        // Separate correctness phase: don't warm or add samples to the original timed control.
        check_paired_standalone(dev, kern, summary.flags);
        return summary.print("moe_iq_paired_control");
    }
    for (const auto& s : shapes) {
        const std::string name = "vj_vm_moe_iq_" + std::to_string(s.type);
        const auto& kern = kernel(dev, 0, path, name, summary);
        run_shape(dev, kern, s, peak, summary);
        // 7 * 37 leaves three active waves. Never add it to the six timed fixtures.
        if (argc == 2 && s.k == 8) run_shape(dev, kern, {s.type, 7, 37, 768, true}, peak, summary, true);
    }
    return summary.print("moe_iq");
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 4; }
