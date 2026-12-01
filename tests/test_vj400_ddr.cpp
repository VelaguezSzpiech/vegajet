// SPDX-License-Identifier: AGPL-3.0-only
// VJ-400 DDR OffloadBackend checks: exact F32 SwiGLU output equality against an
// independent CPU reference for Qwen3MoE- and Mixtral-shaped synthetic experts,
// capacity-tier integration (VRAM refusal / DDR residency / disk streaming) and
// the slot lifecycle of the frozen OffloadBackend contract.
#include "core/capacity_plan.hpp"
#include "core/offload/ddr_backend.hpp"
#include "core/row_source.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

using namespace vegajet;
namespace cut = vegajet::cut;
namespace st = vegajet::status;
namespace tr = vegajet::transport;
using vegajet::offload::DdrBackend;
using vegajet::offload::DdrStats;
using vegajet::offload::ExpertRow;
using vegajet::planning::CapacityInput;
using vegajet::planning::CapacityPlan;
using vegajet::planning::Residency;

namespace {
void check(bool yes, const char* why) {
    if (!yes) throw std::runtime_error(why);
}
template <class F> void rejects(F f, const char* why) {
    bool threw = false;
    try {
        f();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, why);
}
float silu(float x) {
    return x >= 0 ? x / (1 + std::exp(-x)) : x * std::exp(x) / (1 + std::exp(x));
}

// Mirrors ir/cpu.cpp ExpertLinear/ActMul: columns ascending, float accumulation,
// silu(gate)*up, then the down projection over the intermediate ascending.
void reference(const float* gate, const float* up, const float* down, const float* x, float* y, size_t d, size_t f) {
    std::vector<float> act(f);
    for (size_t r = 0; r < f; ++r) {
        float g = 0, u = 0;
        for (size_t c = 0; c < d; ++c) {
            g += gate[r * d + c] * x[c];
            u += up[r * d + c] * x[c];
        }
        act[r] = silu(g) * u;
    }
    for (size_t c = 0; c < d; ++c) {
        float sum = 0;
        for (size_t r = 0; r < f; ++r)
            sum += down[c * f + r] * act[r];
        y[c] = sum;
    }
}

struct Geometry {
    const char* name;
    uint64_t hidden, intermediate, experts, dense, vram_free, ddr_bytes;
    uint32_t expect_vram, expect_ddr, expect_disk;
    uint64_t bytes() const { return 12 * hidden * intermediate; }
};
static const Geometry qwen{"Qwen3MoE-shaped",   512, 2048, 6, 4ull << 20, (4ull << 20) + 2 * 12 * 512 * 2048,
                           2 * 12 * 512 * 2048, 2,   2,    2};
static const Geometry mixtral{"Mixtral-shaped",    256, 1024, 8, 1ull << 20, (1ull << 20) + 12 * 256 * 1024,
                              3 * 12 * 256 * 1024, 1,   3,    4};

// One fixed-row file, row i = gate[F,D] ++ up[F,D] ++ down[D,F] for expert i.
struct Fixture {
    std::string path;
    int fd = -1;
    uint64_t row_bytes, rows;
    std::vector<float> data;
    Fixture(const std::string& dir, const Geometry& g) : row_bytes(g.bytes()), rows(g.experts) {
        std::string name = dir + "/vj400-ddr-XXXXXX";
        std::vector<char> n(name.begin(), name.end());
        n.push_back(0);
        fd = mkstemp(n.data());
        if (fd < 0) throw std::runtime_error("fixture: mkstemp");
        path = n.data();
        data.resize(size_t(row_bytes / sizeof(float) * rows));
        uint64_t state = 0x9e3779b97f4a7c15ull;
        for (auto& value : data) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            value = float((state >> 33) % 2000) / 1000.0f - 1.0f;
        }
        const auto* bytes = reinterpret_cast<const uint8_t*>(data.data());
        size_t written = 0;
        while (written < data.size() * sizeof(float)) {
            const auto n_written = write(fd, bytes + written, data.size() * sizeof(float) - written);
            if (n_written < 0 && errno == EINTR) continue;
            check(n_written > 0, "fixture: write");
            written += size_t(n_written);
        }
        check(fsync(fd) == 0, "fixture: fsync");
    }
    ~Fixture() {
        if (fd >= 0) close(fd);
        if (!path.empty()) unlink(path.c_str());
    }
    const float* expert(uint64_t id) const { return data.data() + id * row_bytes / sizeof(float); }
};

CapacityPlan plan_for(const Geometry& g) {
    CapacityInput in;
    const uint64_t expert_bytes = g.bytes();
    in.dense_bytes = g.dense;
    in.model_bytes = g.dense + expert_bytes * g.experts;
    for (uint64_t i = 0; i < g.experts; ++i)
        in.experts.push_back({{0, uint32_t(i)}, expert_bytes, 1});
    hw::Gpu card;
    card.index = 0;
    card.vram_bytes = 2ull << 30;
    card.bw_gbs = 850;
    HwProfile cards;
    cards.gpus.push_back(card);
    in.reserved_vram.assign(1, card.vram_bytes -
                                   g.vram_free); // not `= {x}`: GCC 13 -Warray-bounds false positive under ASan
    in.stream_window_bytes = 8ull << 20;
    in.stream_row_bytes = 4ull << 20;
    in.host_reserved_bytes = 4ull << 20;
    in.host_ram_bytes = g.ddr_bytes + in.host_reserved_bytes + in.stream_window_bytes;
    in.ram_gbs = 1000;
    in.disk_gbs = 100;
    auto plan = planning::capacity_plan(cards, in);
    check(plan.capacity_fits, "capacity plan must fit");
    return plan;
}

uint32_t tier_count(const CapacityPlan& plan, Residency tier) {
    return uint32_t(
        std::count_if(plan.experts.begin(), plan.experts.end(), [&](const auto& e) { return e.tier == tier; }));
}

Residency tier_of(const CapacityPlan& plan, uint32_t expert) {
    for (const auto& placement : plan.experts)
        if (placement.id.layer == 0 && placement.id.expert == expert) return placement.tier;
    throw std::runtime_error("fixture: expert is not in the plan");
}

std::unique_ptr<load::WeightLoader> open_loader(const Fixture& file, uint32_t slots) {
    load::LoaderOptions o;
    o.slots = slots;
    o.iodepth = slots;
    o.queue_capacity = 8;
    o.io.simulate_unavailable = true;
    return std::make_unique<load::WeightLoader>(
        std::make_unique<load::RowSource>(file.path, file.row_bytes, file.rows, load::SourceMode::Direct), o);
}

cut::RingConfig ring(const Geometry& g, size_t slots) {
    return {slots, g.bytes(), 64};
}
std::vector<ExpertRow> mapping(const Geometry& g) {
    std::vector<ExpertRow> rows;
    for (uint64_t i = 0; i < g.experts; ++i)
        rows.push_back({{0, uint32_t(i)}, i});
    return rows;
}
tr::DeviceBuffer host_f32(const void* data, size_t bytes) {
    return {tr::host_device, reinterpret_cast<uintptr_t>(data), bytes, tr::DType::F32,
            alignof(float),  tr::AddressKind::VirtualAddress};
}
cut::WeightsView weights_of(const float* base, size_t d, size_t f) {
    return {{base, f * d * sizeof(float), f, d, tr::DType::F32},
            {base + f * d, f * d * sizeof(float), f, d, tr::DType::F32},
            {base + 2 * f * d, d * f * sizeof(float), d, f, tr::DType::F32}};
}
void equal_output(const std::vector<float>& expected, const std::vector<float>& got, const char* why) {
    check(expected.size() == got.size(), "output size");
    float worst = 0;
    for (size_t i = 0; i < expected.size(); ++i)
        worst = std::max(worst, std::abs(expected[i] - got[i]));
    if (worst != 0) {
        std::cerr << "max |reference - backend| = " << worst << '\n';
        throw std::runtime_error(why);
    }
}
void fill_input(const Geometry& g, std::vector<float>& x, uint64_t seed) {
    x.resize(size_t(g.hidden));
    for (size_t c = 0; c < x.size(); ++c)
        x[c] = float((c * 37 + seed * 11) % 23) / 11.0f - 1.0f;
}

void tier_plan(const Geometry& g, const CapacityPlan& plan) {
    check(tier_count(plan, Residency::Vram) == g.expect_vram, "VRAM tier count");
    check(tier_count(plan, Residency::Ddr) == g.expect_ddr, "DDR tier count");
    check(tier_count(plan, Residency::Disk) == g.expect_disk, "disk tier count");
    check(plan.ddr_bytes == g.ddr_bytes, "DDR budget");
}

// Every expert is served through fill_from_loader and must match the reference.
void serve_all(const std::string& dir, const Geometry& g) {
    Fixture file(dir, g);
    const auto plan = plan_for(g);
    tier_plan(g, plan);
    auto loader = open_loader(file, 3);
    DdrBackend backend(plan, mapping(g), std::move(loader), g.hidden, g.intermediate, ring(g, 2));
    const size_t d = size_t(g.hidden), f = size_t(g.intermediate);
    std::vector<float> x, expected(size_t(g.hidden)), got(size_t(g.hidden));
    uint64_t ddr_fills_before = 0;
    for (uint64_t id = 0; id < g.experts; ++id) {
        const auto acquired = backend.acquire_slot();
        check(!acquired.error, "acquire refused");
        if (tier_of(plan, uint32_t(id)) == Residency::Vram) {
            const auto refused = backend.fill_from_loader(acquired.slot, {0, uint32_t(id)});
            check(refused.code == st::ErrorCode::InvalidInput && refused.message.find("VRAM") != std::string::npos,
                  "VRAM expert was served as cold");
            check(!backend.release(acquired.slot), "abandoning a refused slot");
            continue;
        }
        fill_input(g, x, id);
        reference(file.expert(id), file.expert(id) + f * d, file.expert(id) + 2 * f * d, x.data(), expected.data(), d,
                  f);
        check(!backend.fill_from_loader(acquired.slot, {0, uint32_t(id)}), "fill_from_loader refused");
        const auto submission =
            backend.compute(acquired.slot, {host_f32(x.data(), d * 4), host_f32(got.data(), d * 4), d});
        check(!submission.error, "compute refused");
        const auto done = backend.wait(submission.ticket, tr::Timeout::max());
        check(done.completion == tr::Completion::Complete && !done.error, "compute failed");
        equal_output(expected, got, "backend output differs from the CPU reference");
        check(!backend.release(acquired.slot), "release refused");
        if (tier_of(plan, uint32_t(id)) == Residency::Ddr) {
            const auto stats = backend.stats();
            check(stats.ddr_fills == ddr_fills_before + 1, "DDR expert preloaded more or less than once");
            ddr_fills_before = stats.ddr_fills;
        }
    }
    const auto stats = backend.stats();
    const uint64_t served = g.experts - g.expect_vram;
    check(stats.ddr_fills == g.expect_ddr && stats.disk_fills == g.expect_disk, "fill accounting");
    check(stats.ddr_resident_bytes == plan.ddr_bytes, "DDR residency bytes");
    check(stats.weight_bytes == served * g.bytes(), "weight byte accounting");
    check(stats.submitted == served && stats.completed == served && !stats.failed, "compute accounting");
    check(stats.in_flight == 0 && stats.peak_in_flight <= 2, "in-flight bound");
    check(stats.input_bytes == served * g.hidden * 4 && stats.output_bytes == served * g.hidden * 4,
          "activation byte accounting");
    check(stats.loader.errors == 0 && stats.loader.reads == g.expect_ddr + g.expect_disk, "loader read accounting");
    check(stats.loader.bytes == (g.expect_ddr + g.expect_disk) * g.bytes(), "loader byte accounting");
    std::cout << g.name << ": VRAM=" << g.expect_vram << " DDR=" << g.expect_ddr << " disk=" << g.expect_disk
              << " served=" << served << " reads=" << stats.loader.reads << " exact-match PASS\n";
}

// Re-filling a DDR expert must not touch the loader again; a disk expert must.
void residency_reuse(const std::string& dir, const Geometry& g) {
    Fixture file(dir, g);
    const auto plan = plan_for(g);
    auto loader = open_loader(file, 4);
    DdrBackend backend(plan, mapping(g), std::move(loader), g.hidden, g.intermediate, ring(g, 3));
    auto ddr = g.experts, disk = g.experts;
    for (uint64_t id = 0; id < g.experts; ++id) {
        if (tier_of(plan, uint32_t(id)) == Residency::Ddr && ddr == g.experts) ddr = id;
        if (tier_of(plan, uint32_t(id)) == Residency::Disk && disk == g.experts) disk = id;
    }
    check(ddr < g.experts && disk < g.experts, "fixture needs one DDR and one disk expert");
    cut::Slot slots[3] = {};
    for (int i = 0; i < 3; ++i) {
        slots[i] = backend.acquire_slot().slot;
        check(slots[i].generation != 0, "acquire refused");
    }
    check(!backend.fill_from_loader(slots[0], {0, uint32_t(ddr)}), "DDR fill refused");
    const auto after_ddr = backend.stats();
    check(after_ddr.ddr_fills == 1, "DDR fill count");
    check(!backend.fill_from_loader(slots[1], {0, uint32_t(ddr)}), "DDR refill refused");
    auto stats = backend.stats();
    check(stats.ddr_fills == 1 && stats.loader.reads == after_ddr.loader.reads, "DDR expert re-read from disk");
    check(stats.ddr_resident_bytes == g.bytes(), "DDR residency double counted");
    check(!backend.fill_from_loader(slots[2], {0, uint32_t(disk)}), "disk fill refused");
    const auto after_disk = backend.stats();
    check(after_disk.disk_fills == 1 && after_disk.loader.reads >= after_ddr.loader.reads, "disk expert not streamed");
    for (int i = 0; i < 3; ++i)
        check(!backend.release(slots[i]), "release refused");
    slots[0] = backend.acquire_slot().slot;
    check(!backend.fill_from_loader(slots[0], {0, uint32_t(disk)}), "second disk fill refused");
    stats = backend.stats();
    check(stats.disk_fills == 2 && stats.ddr_fills == 1, "disk/DDR fill accounting on reuse");
    check(!backend.release(slots[0]), "release refused");
    // A one-slot loader must re-read a disk expert once its row was evicted.
    DdrBackend tight(plan, mapping(g), open_loader(file, 1), g.hidden, g.intermediate, ring(g, 1));
    std::vector<uint32_t> disks;
    for (uint64_t id = 0; id < g.experts; ++id)
        if (tier_of(plan, uint32_t(id)) == Residency::Disk) disks.push_back(uint32_t(id));
    check(disks.size() >= 2, "fixture needs two disk experts");
    for (uint32_t id : {disks[0], disks[1], disks[0]}) {
        const auto slot = tight.acquire_slot();
        check(!tight.fill_from_loader(slot.slot, {0, id}), "tight disk fill refused");
        check(!tight.release(slot.slot), "release refused");
    }
    const auto tight_stats = tight.stats();
    check(tight_stats.disk_fills == 3 && tight_stats.loader.reads == 3 && tight_stats.loader.hits == 0,
          "disk tier cached or not re-read after eviction");
    std::cout << g.name << ": DDR preload once, disk re-read only after eviction PASS\n";
}

// A single loader slot bounds concurrent disk experts; the lease survives until release.
void disk_bound(const std::string& dir, const Geometry& g) {
    Fixture file(dir, g);
    const auto plan = plan_for(g);
    std::vector<uint32_t> disks;
    for (uint64_t id = 0; id < g.experts; ++id)
        if (tier_of(plan, uint32_t(id)) == Residency::Disk) disks.push_back(uint32_t(id));
    check(disks.size() >= 2, "fixture needs two disk experts");
    DdrBackend backend(plan, mapping(g), open_loader(file, 1), g.hidden, g.intermediate, ring(g, 3));
    const auto a = backend.acquire_slot(), b = backend.acquire_slot();
    check(!a.error && !b.error, "acquire refused");
    check(!backend.fill_from_loader(a.slot, {0, disks[0]}), "first disk fill refused");
    const auto blocked = backend.fill_from_loader(b.slot, {0, disks[1]});
    check(blocked.code == st::ErrorCode::Busy, "second disk expert ignored the bounded loader");
    const auto same = backend.acquire_slot();
    check(!same.error, "third acquire refused");
    check(backend.fill_from_loader(same.slot, {0, disks[0]}).code == st::ErrorCode::Busy, "shared disk lease accepted");
    check(!backend.release(same.slot), "release of an unfilled slot");
    const size_t d = size_t(g.hidden), f = size_t(g.intermediate);
    std::vector<float> x, expected(size_t(g.hidden)), got(size_t(g.hidden));
    fill_input(g, x, 3);
    reference(file.expert(disks[0]), file.expert(disks[0]) + f * d, file.expert(disks[0]) + 2 * f * d, x.data(),
              expected.data(), d, f);
    const auto submission = backend.compute(a.slot, {host_f32(x.data(), d * 4), host_f32(got.data(), d * 4), d});
    check(!submission.error, "compute refused");
    check(backend.wait(submission.ticket, tr::Timeout::max()).completion == tr::Completion::Complete, "compute failed");
    check(!backend.release(a.slot), "release refused");
    check(!backend.fill_from_loader(b.slot, {0, disks[1]}), "lease was not returned after release");
    check(!backend.release(b.slot), "release refused");
    std::cout << g.name << ": bounded disk lease (Busy without a free loader slot) PASS\n";
}

// Borrowed-WeightsView fill path, plus contract refusals.
void contract_path(const std::string& dir, const Geometry& g) {
    Fixture file(dir, g);
    const auto plan = plan_for(g);
    DdrBackend backend(plan, mapping(g), open_loader(file, 2), g.hidden, g.intermediate, ring(g, 3));
    const size_t d = size_t(g.hidden), f = size_t(g.intermediate);
    uint32_t ddr = UINT32_MAX, vram = UINT32_MAX;
    for (uint64_t id = 0; id < g.experts; ++id) {
        const auto tier = tier_of(plan, uint32_t(id));
        if (tier == Residency::Ddr && ddr == UINT32_MAX) ddr = uint32_t(id);
        if (tier == Residency::Vram && vram == UINT32_MAX) vram = uint32_t(id);
    }
    check(ddr != UINT32_MAX && vram != UINT32_MAX, "fixture needs DDR and VRAM experts");
    std::vector<float> x, expected(size_t(g.hidden)), got(size_t(g.hidden));
    fill_input(g, x, 9);
    auto acquired = backend.acquire_slot();
    check(!backend.fill(acquired.slot, {0, ddr}, weights_of(file.expert(ddr), d, f)), "borrowed fill refused");
    // Wrong dtype, wrong geometry and a VRAM expert are refused, leaving the slot Filled.
    auto wrong = weights_of(file.expert(ddr), d, f);
    wrong.gate.dtype = tr::DType::F16;
    check(backend.fill(acquired.slot, {0, ddr}, wrong).code == st::ErrorCode::InvalidInput, "wrong dtype accepted");
    auto shrunk = weights_of(file.expert(ddr), d, f);
    shrunk.down.bytes -= 4;
    check(backend.fill(acquired.slot, {0, ddr}, shrunk).code == st::ErrorCode::InvalidInput, "short matrix accepted");
    const auto another = backend.acquire_slot();
    check(backend.fill(another.slot, {0, vram}, weights_of(file.expert(vram), d, f)).message.find("VRAM") !=
              std::string::npos,
          "VRAM expert accepted by fill");
    check(backend.fill_from_loader(another.slot, {0, vram}).message.find("VRAM") != std::string::npos,
          "VRAM expert accepted by fill_from_loader");
    check(backend.fill(another.slot, {0, uint32_t(g.experts)}, weights_of(file.expert(ddr), d, f)).code ==
              st::ErrorCode::InvalidInput,
          "expert outside the plan accepted");
    check(!backend.release(another.slot), "release refused");
    // Compute refusals: hidden width, alias, device buffer, then the real run.
    check(backend.compute(acquired.slot, {host_f32(x.data(), d * 4), host_f32(got.data(), d * 4), d + 1}).error.code ==
              st::ErrorCode::InvalidInput,
          "hidden width mismatch accepted");
    check(backend.compute(acquired.slot, {host_f32(x.data(), d * 4), host_f32(x.data(), d * 4), d}).error.code ==
              st::ErrorCode::InvalidInput,
          "aliased buffers accepted");
    auto on_device = host_f32(got.data(), d * 4);
    on_device.device_index = 0;
    check(backend.compute(acquired.slot, {host_f32(x.data(), d * 4), on_device, d}).error.code ==
              st::ErrorCode::InvalidInput,
          "non-host output accepted");
    check(backend.compute(another.slot, {host_f32(x.data(), d * 4), host_f32(got.data(), d * 4), d}).error.code ==
              st::ErrorCode::InvalidInput,
          "compute on a released slot accepted");
    reference(file.expert(ddr), file.expert(ddr) + f * d, file.expert(ddr) + 2 * f * d, x.data(), expected.data(), d,
              f);
    // Hold the worker so the job is provably still in flight for the Busy/Pending checks (no timing race).
    backend.hold_compute(true);
    const auto submission = backend.compute(acquired.slot, {host_f32(x.data(), d * 4), host_f32(got.data(), d * 4), d});
    check(!submission.error, "compute refused");
    check(backend.release(acquired.slot).code == st::ErrorCode::Busy, "release during compute accepted");
    const auto pending = backend.wait(submission.ticket, tr::Timeout::zero());
    check(pending.completion == tr::Completion::Pending, "zero-timeout wait spun to completion");
    backend.hold_compute(false);
    const auto done = backend.wait(submission.ticket, tr::Timeout::max());
    check(done.completion == tr::Completion::Complete, "compute failed");
    equal_output(expected, got, "borrowed-weight output differs from the reference");
    check(backend.wait(submission.ticket, tr::Timeout::zero()).completion == tr::Completion::Complete,
          "terminal wait not repeatable");
    check(!backend.release(acquired.slot), "release refused");
    const auto stale_wait = backend.wait(submission.ticket, tr::Timeout::zero());
    check(stale_wait.completion == tr::Completion::Failed && !stale_wait.error.message.empty(),
          "released ticket waited");
    check(backend.release(acquired.slot).code == st::ErrorCode::InvalidInput, "stale slot released");
    auto foreign = submission.ticket;
    foreign.issuer += 1000;
    check(backend.wait(foreign, tr::Timeout::zero()).completion == tr::Completion::Failed, "foreign ticket waited");
    const auto fresh = backend.acquire_slot();
    check(fresh.slot.generation > acquired.slot.generation, "slot generation did not advance");
    check(!backend.release(fresh.slot), "release refused");
    std::cout << g.name << ": borrowed fill, refusals, in-flight release guard PASS\n";
}

// Two computes in the queue: the second slot is provably still in flight.
void queued_in_flight(const std::string& dir, const Geometry& g) {
    Fixture file(dir, g);
    const auto plan = plan_for(g);
    DdrBackend backend(plan, mapping(g), open_loader(file, 2), g.hidden, g.intermediate, ring(g, 2));
    uint32_t ddr = UINT32_MAX;
    for (uint64_t id = 0; id < g.experts; ++id)
        if (tier_of(plan, uint32_t(id)) == Residency::Ddr) {
            ddr = uint32_t(id);
            break;
        }
    check(ddr != UINT32_MAX, "fixture needs a DDR expert");
    const size_t d = size_t(g.hidden);
    std::vector<float> x(size_t(g.hidden), 0.25f), out(size_t(g.hidden), 0.f), out2(size_t(g.hidden), 0.f);
    const auto a = backend.acquire_slot(), b = backend.acquire_slot();
    check(!backend.fill_from_loader(a.slot, {0, ddr}) && !backend.fill_from_loader(b.slot, {0, ddr}), "fill refused");
    backend.hold_compute(true); // both jobs stay queued until released below
    const auto first = backend.compute(a.slot, {host_f32(x.data(), d * 4), host_f32(out.data(), d * 4), d});
    const auto second = backend.compute(b.slot, {host_f32(x.data(), d * 4), host_f32(out2.data(), d * 4), d});
    check(!first.error && !second.error, "queued compute refused");
    check(backend.stats().in_flight == 2, "both computes in flight");
    check(backend.release(b.slot).code == st::ErrorCode::Busy, "queued slot released while in flight");
    backend.hold_compute(false);
    check(backend.wait(first.ticket, tr::Timeout::max()).completion == tr::Completion::Complete, "first compute");
    check(backend.wait(second.ticket, tr::Timeout::max()).completion == tr::Completion::Complete, "second compute");
    check(!backend.release(a.slot) && !backend.release(b.slot), "release refused");
    std::cout << g.name << ": queued compute keeps both slots in flight PASS\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        check(argc >= 2, "usage: test_vj400_ddr fixture-directory");
        for (const auto* g : {&qwen, &mixtral}) {
            serve_all(argv[1], *g);
            residency_reuse(argv[1], *g);
            disk_bound(argv[1], *g);
            contract_path(argv[1], *g);
            queued_in_flight(argv[1], *g);
        }
        std::cout << "VJ-400 DDR backend checks PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
