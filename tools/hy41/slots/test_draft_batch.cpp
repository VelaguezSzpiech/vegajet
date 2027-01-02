// SPDX-License-Identifier: AGPL-3.0-only
// CPU only. Exercise the native Q8 DFly2.1 launch planner and its kernel
// argument checker with disjoint rank-relative virtual addresses.
#include "draft_batch.hpp"

#include <cassert>
#include <iostream>

#ifdef NDEBUG
#error "Draft batch tests require active assertions."
#endif

using namespace vegajet::hy41;
using namespace vegajet::hy41::slots;

namespace {
using Engine = draft::EngineDraft;
struct Arena {
    std::array<uint64_t, kCards> next{1ull << 40, 2ull << 40, 3ull << 40};
    std::map<std::pair<uint32_t, std::string>, uint64_t> shared;
    uint64_t allocate(uint32_t r, const std::string& kind, uint64_t bytes) {
        const auto key = std::pair{r, kind};
        const bool immutable = (kind == "weights Q8_0" || kind == "output" ||
                                kind == "output int8" || kind == "token_embd");
        if (immutable && shared.contains(key)) return shared.at(key);
        const auto va = next[r];
        next[r] += aligned(bytes);
        if (immutable) shared[key] = va;
        return va;
    }
    void open(Engine& d) {
        std::array<StepBuffers, kCards> b{};
        std::array<uint64_t, kCards> output{}, inbox{};
        for (unsigned r = 0; r < kCards; ++r) {
            b[r].cur = allocate(r, "cur", kDim * 4);
            for (auto layer : draft::kDraftOf)
                b[r].sparse[layer] = allocate(r, "sparse", far::kRegionBytes);
            output[r] = allocate(r, "output", uint64_t(vocab_range(r).count) * kDim * 2);
            inbox[r] = allocate(r, "inbox", draft::kDraftInboxBytes);
        }
        d.arm = "best6+s4+r3+normv+normf+headp";
        const auto get = [&](uint32_t r, const char* name, uint64_t bytes) { return allocate(r, name, bytes); };
        if (!d.open(far::kRegionTiles * kPool, b, output, inbox, get, true, false, kMaxContext))
            throw std::runtime_error(d.error);
        for (unsigned r = 0; r < kCards; ++r) {
            d.add_screen(r, allocate(r, "output int8", uint64_t(vocab_range(r).count / 64) * kHeadTile));
            for (unsigned row = 0; row < far::kRowsMax; ++row) {
                if (row) d.add_row(r, row, allocate(r, "cur", kDim * 4));
                uint64_t region[kLayers]{};
                for (auto l : draft::kDraftOf) region[l] = allocate(r, "region", far::kRegionBytes);
                d.add_region(r, row, region);
            }
        }
        d.filled = Engine::kRing;
        d.started = true; // descriptor-only test: no device work occurs
        if (!d.use(true, true, false, true, true, true, true)) throw std::runtime_error(d.error);
        d.limit = .8f;
    }
};

size_t compare(const draft::LaunchPlan& a, const draft::LaunchPlan& b) {
    size_t count = 0;
    for (size_t r = 0; r < kCards; ++r) {
        assert(a.l[r].size() == b.l[r].size());
        for (size_t j = 0; j < a.l[r].size(); ++j) {
            const auto& x = a.l[r][j];
            const auto& y = b.l[r][j];
            if (x.kernel != y.kernel || x.groups != y.groups || x.block != y.block ||
                x.barrier != y.barrier || x.ka != y.ka)
                throw std::runtime_error("launch mismatch " + x.kernel);
            ++count;
        }
    }
    return count;
}

void replay() {
    Pages slots(8, kMaxContext, 128, 0, {3, 3, 3});
    Arena virtual_space;
    std::array<Engine, 8> devices;
    std::vector<DraftSlot> rows;
    auto live = [&](Handle h) { return slots.live(h); };
    for (unsigned i = 0; i < devices.size(); ++i) {
        auto& d = devices[i];
        virtual_space.open(d);
        rows.push_back({slots.acquire(i, std::make_shared<Identity>()), &d, 2047 + i, i % 4, 482 + i});
    }
    DraftBatch batch;
    for (unsigned n : {1, 2, 4, 8}) {
        auto active = std::span<DraftSlot>(rows).first(n);
        size_t launches = 0;
        for (uint32_t base : {1024u, 2047u, 2633u, 3497u, 262140u, 980144u, kMaxContext - 16u}) {
            for (auto& s : active) {
                s.position = base + s.handle.slot;
                const auto block = Engine::kRing / 2;
                s.engine->filled = s.position / block * block + Engine::kRing;
                if (base == 980144) s.engine->tag = Engine::kTagWrap + 1;
            }
            assert(batch.prepare(active, live));
            std::vector<draft::LaunchPlan> serial(n);
            std::vector<uint32_t> after(n);
            for (unsigned i = 0; i < n; ++i) {
                auto& s = active[i];
                s.bonus += 1;
                auto copy = *s.engine;
                if (!copy.step(s.position, s.bonus, false, serial[i], s.row))
                    throw std::runtime_error(copy.error);
                after[i] = copy.tag;
            }
            auto plans = batch.take(active, live);
            assert(plans && !batch.take(active, live));
            for (unsigned i = 0; i < n; ++i) {
                assert(active[i].engine->tag == after[i]);
                launches += compare((*plans)[i], serial[i]);
            }
        }
        std::cout << "PASS active=" << n << " scalar_vs_prepared_launches=" << launches << '\n';
    }
    const auto tag = devices[0].tag;
    assert(batch.prepare(rows, live));
    devices[7].c[1].scratch += 256;
    assert(!batch.take(rows, live) && devices[0].tag == tag);
    devices[7].c[1].scratch -= 256;
    assert(batch.prepare(rows, live));
    ++devices[7].tag;
    assert(!batch.take(rows, live) && devices[0].tag == tag);
    assert(batch.prepare(rows, live));
    ++rows[7].position;
    assert(!batch.take(rows, live));
    --rows[7].position;
    assert(batch.prepare(rows, live));
    rows[7].bonus = kVocab;
    assert(!batch.take(rows, live) && devices[0].tag == tag);
    rows[7].bonus = 9;
    assert(batch.prepare(rows, live));
    assert(!batch.take(std::span<DraftSlot>(rows).first(7), live));
    assert(batch.prepare(rows, live));
    assert(slots.release(rows[7].handle));
    rows[7].handle = slots.acquire(7, std::make_shared<Identity>());
    assert(!batch.take(rows, live));
    rows[7].engine = rows[1].engine;
    assert(!batch.prepare(rows, live));
    std::cout << "PASS stale address, exchange tag, position, token, count, generation, alias rejection\n";
}

void correction() {
    for (unsigned n : {1u, 2u, 4u, 8u}) {
        std::vector<Correction> work;
        for (unsigned i = 0; i < n; ++i) work.push_back({100u * (i + 1), 3, .8f});
        const auto sums = [](uint32_t, uint32_t, uint32_t prev) {
            Partials p;
            p.rank[0].fill(1e20f);
            p.rank[1].fill(-1e20f);
            p.rank[2].fill(float(prev));
            p.scale = .5f;
            return p;
        };
        std::array<unsigned, 3> sizes{};
        const auto project = [&](uint32_t j, std::span<const CorrectionRow> rows) {
            std::vector<Pick> result;
            sizes[j] = rows.size();
            for (const auto& r : rows) {
                assert(std::ranges::all_of(r.values, [&](float x) { return x * 2 == r.predecessor; }));
                const auto initial = r.predecessor / 100;
                result.push_back({r.predecessor + 1, (initial % 4 == j) ? .1f : .95f});
            }
            return result;
        };
        auto batched = correct(work, sums, project);
        const auto batch_sizes = sizes;
        for (unsigned i = 0; i < n; ++i) {
            auto scalar = correct(std::span<const Correction>(&work[i], 1), sums, project);
            assert(scalar[0].size() == batched[i].size());
            for (unsigned j = 0; j < scalar[0].size(); ++j) {
                assert(scalar[0][j].token == batched[i][j].token && scalar[0][j].confidence == batched[i][j].confidence);
                assert(batched[i][j].token == work[i].bonus + 1 + j);
            }
        }
        std::cout << "PASS correction control active=" << n << " widths=" << batch_sizes[0] << ','
                  << batch_sizes[1] << ',' << batch_sizes[2] << '\n';
    }
}
} // namespace
int main() {
    replay();
    correction();
}
