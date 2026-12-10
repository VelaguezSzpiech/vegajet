// SPDX-License-Identifier: AGPL-3.0-only
#include "tests/bench_op_common.hpp"
#include "ops/kernels/vj_vm_ar.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include <array>
#include <limits>

namespace {
using namespace vegajet;
using namespace vjbench;
struct Launch { uint64_t program; uint32_t ops, cache; uint64_t status; };
static_assert(sizeof(Launch) == 24);
struct Rank {
    vmar::ArTileDesc ar{};
    vm::ArgmaxDesc argmax{};
    uint64_t arg, input, output;
    Launch launch;
    std::vector<float> data;
};

void bench(kfd::Device& dev, const std::vector<kfd::LoadedKernel>& kernels, bool tropical, bool hidden,
           Summary& summary) {
    const uint32_t n = static_cast<uint32_t>(kernels.size());
    const uint32_t ar_rows = hidden ? 3001 : 3072;
    const uint32_t tile_rows = 256;
    const bool fp16 = !hidden;
    std::vector<Rank> ranks(n);
    uint32_t row0 = 0;
    for (uint32_t r = 0; r < n; ++r) {
        auto& state = ranks[r];
        auto& a = dev.vram_arena(r);
        a.reset();
        const uint32_t rows = tropical ? (hidden ? 160u + (r == n - 1 ? 32u : 0u) : 256u) : ar_rows;
        state.input = a.alloc(rows * sizeof(float));
        state.output = a.alloc(rows * sizeof(float));
        state.launch = {a.alloc(sizeof(vm::VjVmOpDesc)), 1, 0, a.alloc(sizeof(uint32_t))};
        state.arg = a.alloc(tropical ? sizeof(vm::ArgmaxDesc) : sizeof(vmar::ArTileDesc));
        state.data.resize(rows);
        for (uint32_t j = 0; j < rows; ++j) state.data[j] = float(int((j + r * 7) % 29) - 14) / 8.0f;
        if (tropical) state.data[3] = 4.0f; // equal global maxima; rank zero must win
        put(dev, r, state.input, state.data);
        for (uint32_t peer = 0; peer < n; ++peer) {
            const uint64_t f = dev.mailbox_flags_gpu_va() + peer * kfd::kArFlagGpuBytes;
            const auto payload = dev.p2p_payload_slice_va(peer);
            check(payload && dev.p2p_payload_slice_bytes(peer) >= 2ull * n * ar_rows * sizeof(float),
                  "BAR0 peer payload does not fit");
            state.ar.peer_rx[peer] = payload;
            state.ar.peer_flag[peer] = f;
            state.argmax.peer_pair[peer] = f + kfd::kArFlagGpuBytes - 512;
            state.argmax.peer_flag[peer] = f + kfd::kArFlagGpuBytes - 256;
        }
        state.ar.partial = state.input;
        state.ar.out = state.output;
        state.ar.rx = state.ar.peer_rx[r];
        state.ar.flag = state.ar.peer_flag[r];
        state.ar.me = r;
        state.ar.n = n;
        state.ar.rows = rows;
        state.ar.tile_rows = tile_rows;
        state.ar.reserved[0] = fp16 ? vmar::kArFlagFp16Wire : 0;
        state.argmax.logits = state.input;
        state.argmax.out_next = state.output;
        state.argmax.rows = rows;
        state.argmax.row_offset = row0;
        state.argmax.me = r;
        state.argmax.n = n;
        row0 += rows;
        vm::VjVmOpDesc op{};
        op.opcode = tropical ? vm::ReduceArgmax : vm::ArTile;
        op.ptr0 = state.arg;
        put(dev, r, state.launch.program, std::vector{op});
    }
    dev.reset_allreduce_mailboxes();
    uint32_t epoch = 0;
    const auto poison = [&] {
        ++epoch;
        for (uint32_t r = 0; r < n; ++r) {
            auto& s = ranks[r];
            if (tropical) {
                s.argmax.epoch = epoch;
                put(dev, r, s.arg, std::vector{s.argmax});
                put(dev, r, s.output, std::vector<uint32_t>{UINT32_MAX});
            } else {
                s.ar.epoch = epoch;
                put(dev, r, s.arg, std::vector{s.ar});
                put(dev, r, s.output, std::vector<float>(ar_rows, std::numeric_limits<float>::quiet_NaN()));
            }
            put(dev, r, s.launch.status, std::vector<uint32_t>{0});
        }
    };
    const auto read = [&] {
        std::vector<float> out;
        for (uint32_t r = 0; r < n; ++r) {
            const auto& s = ranks[r];
            if (tropical) out.push_back(float(get<uint32_t>(dev, r, s.output, 1)[0]));
            else {
                auto values = get<float>(dev, r, s.output, ar_rows);
                out.insert(out.end(), values.begin(), values.end());
            }
            out.push_back(float(get<uint32_t>(dev, r, s.launch.status, 1)[0]));
        }
        return out;
    };
    const auto oracle = [&] {
        std::vector<float> expected;
        std::vector<float> sum(ar_rows, 0);
        uint32_t id = 0;
        if (tropical) {
            float best = -std::numeric_limits<float>::infinity();
            for (const auto& s : ranks) for (uint32_t j = 0; j < s.data.size(); ++j) {
                if (s.data[j] > best) { best = s.data[j]; id = s.argmax.row_offset + j; }
            }
        } else {
            for (const auto& s : ranks) for (uint32_t j = 0; j < ar_rows; ++j) sum[j] += s.data[j];
        }
        for (uint32_t r = 0; r < n; ++r) {
            if (tropical) expected.push_back(float(id));
            else expected.insert(expected.end(), sum.begin(), sum.end());
            expected.push_back(0); // device timeout/error status
        }
        return expected;
    };
    const auto enqueue = [&] {
        const uint32_t wgs = tropical ? 1u : (ar_rows + tile_rows - 1) / tile_rows;
        for (uint32_t r = 0; r < n; ++r) {
            check(dev.enqueue_kernel(r, kernels[r], wgs * 256, 1, 1, 256, 1, 1,
                                     &ranks[r].launch, sizeof(Launch)), "BAR0 enqueue failed");
        }
        for (uint32_t r = 0; r < n; ++r) check(dev.submit_batch(r), "BAR0 submit failed");
    };
    const auto wait = [&] {
        for (uint32_t r = 0; r < n; ++r) check(dev.wait_idle(r), "BAR0 wait failed");
    };
    auto flags = verify(poison, [&] { enqueue(); wait(); }, read, [&] {
        auto& s = ranks.back();
        s.data[5] = 8.0f;
        put(dev, n - 1, s.input, s.data);
    }, oracle, [](float a, float b) { return a == b; });
    const auto expected = oracle();
    const double us = measure(poison, enqueue, wait, [&] { return read() == expected; }, flags);
    summary.flags.combine(flags);
    const auto label = tropical ? "tropical_argmax" : "allreduce";
    const auto wire_bytes = tropical ? sizeof(vm::ArgmaxPair) : ar_rows * (fp16 ? 2 : 4);
    // Payload over PCIe is not HBM traffic; report its latency and size, not pretend GB/s of HBM.
    summary.sample("{\"collective\":\"" + std::string(label) + "\",\"ranks\":" + std::to_string(n) +
                   ",\"wire_bytes\":" + std::to_string(wire_bytes) +
                   ",\"hidden\":" + (hidden ? "true}" : "false}"), us, 0, 1);
}
} // namespace

int main(int argc, char** argv) try {
    const auto dir = code_path(argc, argv);
    kfd::Device dev;
    std::string why;
    check(dev.init(0.125, 16, &why), why);
    check(dev.num_gpus() >= 2 && dev.num_gpus() <= vmar::kMaxCards &&
          dev.allreduce_transport() == kfd::AllReduceTransport::PeerBarP2P && dev.mailbox_flags_gpu_va(),
          "BAR0 operator requires 2–4 gfx906 ranks with direct peer BAR0");
    const auto vm = dir + "/vj_universal_vm.hsaco";
    Summary summary;
    std::vector<kfd::LoadedKernel> kernels;
    for (size_t r = 0; r < dev.num_gpus(); ++r) {
        load(dev, dir + "/vj_kfd_base.hsaco", r);
        load(dev, vm, r);
        kernels.push_back(kernel(dev, r, vm, "vj_vm_attn_block", summary));
    }
    for (bool tropical : {false, true}) for (bool hidden : {false, true}) bench(dev, kernels, tropical, hidden, summary);
    return summary.print("ar_bar0");
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 4; }
