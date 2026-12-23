// SPDX-License-Identifier: AGPL-3.0-only
// Synthetic seed/result parity plus real KFD host replay on an in-memory AQL
// ring. No device discovery, ioctls, queue creation or GPU execution.
#include "core/ds41_raw_zero_host.hpp"
#include "core/ds41_verify_zero_host.hpp"
#include "core/kfd_aql.hpp"
#include "core/quant_repacker.hpp"
#include "core/vm_engine.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <limits>

namespace vegajet::kfd {
struct RawPrebakedCpuTest {
    static void run() {
        constexpr size_t nr = 2, slots = 2048;
        Device dev;
        dev.queues_.resize(nr);
        dev.active_compute_ranks_ = nr;
        std::array<std::vector<AqlDispatchPacket>, nr> rings;
        std::array<std::vector<uint8_t>, nr> args;
        std::array<uint64_t, nr> rd{}, wr{}, db{};
        std::array<AmdSignal, nr> sig{};
        const uint32_t ranks[nr]{0, 1};
        for (size_t t = 0; t < nr; ++t) {
            auto& q = dev.queues_[t];
            rings[t].resize(slots);
            args[t].resize(slots * 1024);
            q.queue_active = true;
            q.ring_buf.host_ptr = rings[t].data();
            q.read_ptr = &rd[t]; q.write_ptr = &wr[t]; q.doorbell = &db[t];
            q.completion_sig = &sig[t];
            q.kernarg_host = args[t].data(); q.kernarg_va = 0x100000000ull;
            q.rw_ptr_buf.va = 0x200000000ull;
            q.ring_guard.retune(slots);
        }
        LoadedKernel kernel{};
        kernel.kd_gpu_va = 0x300000000ull;
        kernel.kernarg_size = 24;
        uint32_t pos = 0;
        std::vector<AqlPrebakedDispatch> ds(3);
        for (auto& d : ds) {
            d.kernel = &kernel; d.grid_x = 256;
            d.kernargs = &pos; d.kernarg_bytes = sizeof(pos);
        }
        ds.front().system_collective = 1; // coherent input
        ds.back().system_collective = 1;  // coherent output
        auto slice = [&](uint64_t key, bool expect_reuse) {
            const auto prior = wr;
            assert(dev.submit_group(ranks, nr, ds.size(), [&](size_t t) {
                bool reused = !expect_reuse;
                assert(dev.stage_raw_prebaked(t, ds, nullptr, &reused, key) == PrebakedStatus::Submitted);
                assert(reused == expect_reuse && wr == prior);  // staged, not published
                const auto& q = dev.queues_[t];
                assert(rings[t][prior[t] % slots].header == kPacketTypeInvalid);
                assert(q.kernarg_slot == 0); // high, not the legacy low slots
                return true;
            }, true));
            for (size_t t = 0; t < nr; ++t) {
                assert(wr[t] == prior[t] + ds.size() + 1 && db[t] == wr[t] - 1);
                const auto& first = rings[t][prior[t] % slots];
                const auto& last = rings[t][(wr[t] - 1) % slots];
                assert(first.header == make_aql_header(kPacketTypeKernelDispatch, true, kFenceScopeSystem,
                                                       kFenceScopeSystem));
                assert(last.header == prebaked_completion_header());
                uint32_t patched = 0;
                std::memcpy(&patched, args[t].data() + (first.kernarg_address - dev.queues_[t].kernarg_va), 4);
                assert(patched == pos);
                rd[t] = wr[t]; sig[t].value = 0;  // simulate CP fetch + completion, no hardware
            }
        };
        for (pos = 1; pos <= 800; ++pos) {
            slice(1, pos > 1);
            slice(2, pos > 1);
        }
        const auto prior = wr;
        const auto bells = db;
        assert(!dev.submit_group(ranks, nr, ds.size(), [&](size_t t) {
            if (t == 1) return false;
            return dev.stage_raw_prebaked(t, ds, nullptr, nullptr, 1) == PrebakedStatus::Submitted;
        }, true));
        assert(wr == prior && db == bells);
        assert(sig[0].value == 0 && dev.queues_[0].next_write_idx == prior[0]);
        slice(1, true); // rollback keeps a valid template and cannot expose stale headers
    }
};
} // namespace vegajet::kfd

namespace {
using namespace vegajet;
using namespace vegajet::vmengine;
constexpr uint32_t cols = 5120, hc = 4, ranks = 3;

IoBlock run_head(const float* hidden) {
    IoBlock out{};
    float best = -std::numeric_limits<float>::infinity();
    for (uint32_t c = 0; c < cols; ++c) {
        if (hidden[c] > best) { best = hidden[c]; out.next = static_cast<int32_t>(c); }
    }
    std::memcpy(&out.reserved[11], &best, sizeof(best));
    return out;
}

IoBlock gather_result(const IoBlock& io) {
    rawhost::ResultSlot slot{};
    const auto va = reinterpret_cast<uint64_t>(&slot);
    slot = rawhost::result_slot<IoBlock>(va);
    for (const auto& rec : slot.records)
        std::memcpy(reinterpret_cast<void*>(rec.dst), reinterpret_cast<const uint8_t*>(&io) + rec.src_or_value,
                    rec.dwords * sizeof(uint32_t));
    return rawhost::result<IoBlock>(slot);
}

void parity() {
    const size_t rb = vjds41seed::q8_row_bytes(cols);
    std::vector<uint8_t> disk(rb), pinned(rb);
    std::vector<float> decoded(cols), got(cols), x(cols), res(cols), residual(cols, 0.0f);
    std::vector<float> hc_ref(cols * hc), hc_got(cols * hc);
    for (unsigned tok = 0; tok < 9; ++tok) {
        for (uint32_t b = 0; b < cols / 32u; ++b) {
            // Include both signed zeros, smallest subnormal and largest finite fp16 scale.
            const uint16_t scales[]{0u, 0x8000u, 1u, 0x8001u, 0x7bffu, 0x3c00u, 0x2d04u};
            const uint16_t scale = scales[(b + tok) % 7];
            disk[34 * b] = uint8_t(scale);
            disk[34 * b + 1] = uint8_t(scale >> 8);
            for (uint32_t j = 0; j < 32; ++j)
                disk[34 * b + 2 + j] = uint8_t(b * 13 + j * 7 + tok * 9);
        }
        assert(rawhost::finite_q8_scales(disk.data(), rb));
        assert(quant::DecoderRegistry::instance().decode_row_f32(quant::DiskQuantType::Q8_0,
                                                                 disk.data(), decoded.data(), cols));
        size_t old_calls = 0, old_bytes = 0, new_calls = 0, new_bytes = 0;
        for (uint32_t rank = 0; rank < ranks; ++rank) {
            auto copy = [&](float* dst, const float* src, size_t words) {
                std::memcpy(dst, src, words * sizeof(float)); ++old_calls; old_bytes += words * sizeof(float);
            };
            for (uint32_t h = 0; h < hc; ++h)
                std::memcpy(hc_ref.data() + h * cols, decoded.data(), cols * sizeof(float));
            copy(x.data(), decoded.data(), cols);
            copy(res.data(), residual.data(), cols);
            copy(hc_got.data(), hc_ref.data(), cols * hc);
        }
        assert(rawhost::seed_geometry({1, 0x100000, 0x200000, 0x300000, 0, cols, hc}, rb));
        assert(!rawhost::seed_geometry({1, 0x100000, 0x100000, 0x300000, 0, cols, hc}, rb));
        rawhost::stage_q8(pinned.data(), disk.data(), rb, new_calls, new_bytes);
        assert(new_calls == 1 && new_bytes == 5440 && new_calls < old_calls && new_bytes < old_bytes);
        zerohost::decode_q8_row_kernel_ref(pinned.data(), cols, got.data());
        assert(std::memcmp(x.data(), got.data(), cols * sizeof(float)) == 0);
        assert(std::memcmp(res.data(), residual.data(), cols * sizeof(float)) == 0);
        for (uint32_t h = 0; h < hc; ++h)
            assert(std::memcmp(hc_got.data() + h * cols, got.data(), cols * sizeof(float)) == 0);
        const auto expected = run_head(hc_ref.data());
        const auto wire = run_head(got.data());
        const auto result = gather_result(wire);
        assert(expected.next == result.next && expected.reserved[11] == result.reserved[11] && !result.status);
        auto bad = wire;
        bad.next ^= 1;
        bad.status = 2;
        const auto rejected = gather_result(bad);
        assert(rejected.status == 2 && rejected.next != expected.next);
        // Corrupt a code in a block with nonzero scale; comparison must fail.
        pinned[34 * 4 + 2] ^= 1;
        zerohost::decode_q8_row_kernel_ref(pinned.data(), cols, got.data());
        if ((4 + tok) % 7 >= 2) assert(std::memcmp(x.data(), got.data(), cols * sizeof(float)) != 0);
    }
    disk[1] = 0x7c;
    assert(!rawhost::finite_q8_scales(disk.data(), rb));
}
} // namespace

int main() {
    parity();
    vegajet::kfd::RawPrebakedCpuTest::run();
    std::puts("raw seed/result bit parity and two-slice AQL cache replay: OK");
}
