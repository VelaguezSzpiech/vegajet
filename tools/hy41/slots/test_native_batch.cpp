// SPDX-License-Identifier: AGPL-3.0-only
// CPU tests for the pinned optional host. Read GGUF metadata for the exact
// weight planner. All device addresses below are virtual test addresses.
#include "tools/hy41/slots/native_batch.hpp"
#include "core/hy41_synth_guard.hpp"
#include "core/hy41_loader.hpp"
#include "core/hy41_card_inputs.hpp"

#include <cassert>
#include <iostream>

using namespace vegajet::hy41;
using slots::RawBatch;
namespace {
struct Case {
    std::string name;
    std::vector<uint32_t> tokens;
    uint32_t gen;
    bool nudge = false, trace = false;
    std::set<uint32_t> at{};
};
struct Row {
    float v[kCards]{};
    uint32_t id[kCards]{}, best{};
};
template<typename F>
void rejects(F fn) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::logic_error("bad state accepted");
}
std::vector<Case> make_cases(uint32_t n, uint32_t length, uint32_t outputs, bool varied = false) {
    std::vector<Case> v;
    for (uint32_t m = 0; m < n; ++m) {
        v.push_back({"case-" + std::to_string(m),
                     std::vector<uint32_t>(length - (varied ? 239 * m : 0)), outputs});
        auto& t = v.back().tokens;
        for (size_t j = 0; j < t.size(); ++j) t[j] = (m * 173u + j * 19u) % kVocab;
    }
    return v;
}

void state() {
    for (const auto* bad : {"", "0", "00", "1j", "-1", "4294967297", "1048577", " 1", "1 "})
        rejects([&] { (void)slots::raw_number(bad); });
    for (const auto* bad : {"", "0", "01", "5", "8", "2 "})
        rejects([&] { (void)slots::raw_width(bad); });
    assert(slots::raw_number("1048576") == kMaxContext && slots::raw_width("4") == 4);
    auto valid = make_cases(2, 2048, 1024);
    for (uint32_t i = 0; i < 10; ++i) {
        auto bad = valid;
        if (i == 0) bad[1].name = bad[0].name;
        if (i == 1) bad[0].name = "../secrets";
        if (i == 2) bad[0].tokens.clear();
        if (i == 3) bad[0].tokens.push_back(1);
        if (i == 4) bad[0].tokens[7] = kVocab;
        if (i == 5) bad[1].nudge = true;
        if (i == 6) bad[1].trace = true;
        if (i == 7) bad[1].at.insert(4);
        if (i == 8) --bad[0].gen;
        if (i == 9) ++bad[0].gen, ++bad[1].gen;
        rejects([&] { RawBatch x(2, 3072, far::kFar8, bad); });
    }
    rejects([&] { RawBatch x(1, 3072, far::kFar8, valid); });
    rejects([&] { RawBatch x(2, 3072, far::kFar5, valid); });
    rejects([&] { RawBatch x(2, 3080, far::kFar8, valid); });
    far::Buffers zero{};
    rejects([&] { slots::separate_inbox(zero, 0); });
    rejects([&] { slots::separate_inbox(zero, 4); });

    uint64_t completions = 0;
    for (uint32_t n : {1u, 2u, 3u, 4u}) {
        for (uint32_t length : {1u, 2048u, 258048u, 520192u, 1044480u}) {
            const uint32_t context = std::max(262144u, length + 4096u);
            auto cases = make_cases(n, length, 4096, length > 2048);
            RawBatch x(n, context, slots::format_for(context), cases);
            std::vector<Row> rows(n);
            auto commit = [&](uint32_t ticket) { x.commit(ticket, std::span<const Row>(rows)); };
            while (!x.done()) {
                const auto epoch = x.epoch();
                const auto toks = x.inputs();
                for (uint32_t m = 0; m < n; ++m) {
                    const auto p = (length > 2048 ? length - 1 - m * 239 : 0) + epoch;
                    assert(x.pos(m) == p && toks[m] == cases[m].tokens.at(p));
                    for (int j : {1, 2})
                        assert(x.previous(m, j) == (p < unsigned(j) ? -1 : int64_t(cases[m].tokens.at(p - j))));
                    for (uint32_t c = 0; c < kCards; ++c) {
                        rows[m].id[c] = vocab_range(c).begin + (p + m) % vocab_range(c).count;
                        rows[m].v[c] = (p + m) % kCards == c ? 1.f : -1.f;
                    }
                    rows[m].best = rows[m].id[(p + m) % kCards];
                }
                if (!epoch) {
                    rejects([&] { commit(1); });
                    rejects([&] { x.commit(0, std::span<const Row>(rows.data(), n - 1)); });
                    auto& q = rows.back();
                    const auto known = q;
                    q.id[1] = 0;
                    rejects([&] { commit(0); });
                    q = known; q.v[2] = NAN;
                    rejects([&] { commit(0); });
                    q = known; q.best = kVocab;
                    rejects([&] { commit(0); });
                    q = known;
                    assert(x.epoch() == 0 && x.inputs() == toks && x.result(0).logits.empty());
                }
                commit(epoch);
                if (epoch >= x.prompt_steps()) {
                    for (uint32_t m = 0; m < n; ++m) {
                        cases[m].tokens.push_back(rows[m].best);
                        const auto& logits = x.result(m).logits;
                        for (uint32_t c = 0; c < kCards; ++c) {
                            const auto bits = logits[logits.size() - kCards + c];
                            assert(bits >> 32 == rows[m].id[c]);
                            assert(std::bit_cast<float>(uint32_t(bits)) == rows[m].v[c]);
                        }
                        ++completions;
                    }
                }
            }
            rejects([&] { commit(x.epoch()); });
            rejects([&] { (void)x.inputs(); });
            for (uint32_t m = 0; m < n; ++m) assert(x.result(m).ids == cases[m].tokens);
        }
    }
    std::cout << "PASS scripted target completions=" << completions
              << " independent Engram histories, partial failure, stale epoch\n";
}
struct Plan {
    SynthGuard guard;
    uint64_t next[kCards]{1ull << 40, 2ull << 40, 3ull << 40};
    uint64_t bytes[kCards]{};
    uint64_t inbox[kCards]{};
    static constexpr uint64_t far_offset = (kRowsInboxBytes + 4095u) & ~4095ull;
    std::vector<CardWeights> weights;
    Loader loader;
    uint64_t get(uint32_t card, uint64_t n, bool box = false) {
        auto at = next[card];
        next[card] += (n + 255u) & ~255ull;
        guard.add(card, at, n, box);
        return at;
    }
    explicit Plan(const char* part1) {
        if (!loader.open(part1)) throw std::runtime_error(loader.error);
        ExpertPack pack{};
        pack.want = [](uint32_t) { return true; };
        pack.gu = [](uint8_t*, const uint8_t*, const uint8_t*, uint32_t) { std::abort(); };
        pack.down = [](uint8_t*, const uint8_t*, uint32_t) { std::abort(); };
        pack.pair = [](uint8_t*, const uint8_t*, const uint8_t*, uint32_t, uint32_t) { std::abort(); };
        if (!loader.plan([&](uint32_t c, uint64_t n, const std::string&) { return get(c, n); },
                         weights, {0, 1, 2}, kLayers, kJoinShared | kJoinUpDown | kRouterBf16,
                         kWhole, &pack)) throw std::runtime_error(loader.error);
        for (uint32_t c = 0; c < kCards; ++c) {
            bytes[c] = next[c] - ((c + 1ull) << 40);
            inbox[c] = get(c, far_offset + far::kInboxBytes, true);
            std::cout << "GGUF metadata rank=" << c << " planned_weights_B=" << bytes[c] << '\n';
        }
    }
};

template<typename T>
T args(const Launch& x) {
    assert(x.bytes == sizeof(T));
    T v;
    std::memcpy(&v, x.ka, sizeof v);
    return v;
}
uint64_t serial_descriptors = 0, independent_inputs = 0;
uint64_t total_launches = 0, total_checks = 0, total_copies = 0, total_graphs = 0;
std::set<std::string> symbols;
void history(Plan& plan) {
    for (uint32_t n : {2u, 4u}) for (uint32_t context : {262144u, 524288u, 1048576u}) {
        for (bool varied : {false, true}) {
            auto cases = make_cases(n, context - 4096, 4096, varied);
            RawBatch batch(n, context, slots::format_for(context), cases);
            std::vector<Row> rank(n);
            std::set<std::vector<uint32_t>> distinct;
            while (!batch.done()) {
                const auto input = batch.inputs();
                for (uint32_t m = 0; m < n; ++m) {
                    const auto& serial = cases[m].tokens;
                    const auto pos = batch.pos(m);
                    assert(serial.size() == pos + 1u && serial.back() == input[m]);
                    uint64_t e0[4][16], e1[4][16];
                    engram_ids(plan.loader.meta, input[m], batch.previous(m, 1), batch.previous(m, 2), e0);
                    engram_ids(plan.loader.meta, serial.back(), serial.at(serial.size() - 2),
                               serial.at(serial.size() - 3), e1);
                    assert(!std::memcmp(e0, e1, sizeof e0));
                    StepInputs a{}, b{};
                    fill_rope(a, pos);
                    fill_rope(b, uint32_t(serial.size() - 1));
                    assert(!std::memcmp(a.rope, b.rope, offsetof(StepInputs, engram) - offsetof(StepInputs, rope)));
                    for (uint32_t c = 0; c < kCards; ++c) {
                        rank[m].v[c] = (m + pos) % 3 == c ? 1.f : -1.f;
                        rank[m].id[c] = vocab_range(c).begin + (pos * 193u + m * 31u) % vocab_range(c).count;
                    }
                    rank[m].best = rank[m].id[(m + pos) % 3];
                    cases[m].tokens.push_back(rank[m].best);
                    ++independent_inputs;
                }
                batch.commit(batch.epoch(), std::span<const Row>(rank));
            }
            for (uint32_t m = 0; m < n; ++m) {
                const auto& row = batch.result(m);
                assert(row.ids == cases[m].tokens);
                distinct.emplace(row.ids.begin() + row.first, row.ids.end());
            }
            assert(distinct.size() == n);
        }
    }
    std::cout << "PASS serial vs independent metadata Engram and RoPE inputs=" << independent_inputs
              << " widths=2,4 equal and ragged deep positions" << '\n';
}
void graph(Plan& plan, uint32_t context, std::span<const std::vector<Case>> turns) {
    const auto fmt = slots::format_for(context);
    const auto cases = make_cases(4, context - 4096, 4096, true);
    RawBatch batch(4, context, fmt, cases);
    for (uint32_t c = 0; c < kCards; ++c) {
        auto& w = plan.weights[c];
        const auto one = [&](uint64_t n) { return plan.get(c, n); };
        const auto allocate = [&](const char*, uint64_t bytes) { return one(bytes); };
        RowAlloc rows(allocate, kSiteRowsMax);
        auto b0 = alloc_step(std::ref(rows), context, kLayers, false, true);
        auto f0 = far::alloc(std::ref(rows), context, fmt, kLayers);
        b0.inbox = plan.inbox[c];
        b0.status = b0.inbox + kInboxBytes;
        for (uint32_t j = 0; j < kCards; ++j) f0.inbox[j] = plan.inbox[j] + Plan::far_offset;
        Switches on{};
        assert(parse_switches("ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64+downsl+engram3", on));
        const auto small = [](uint32_t f) { return f == kIQ3_XXS || f == kIQ2_S || f == kIQ2_XXS; };
        FusedWeights fw{};
        fw.units = on.units;
        fw.iq2 = on.iq2;
        for (uint32_t l = 0; l < kLayers; ++l) {
            const auto& layer = w.layer[l];
            fw.sh_gu[l] = layer.sh_gu;
            fw.up_down[l] = layer.up_down;
            fw.site4[layer.hc_ffn_fn] = one(kSite4Bytes);
            if (l && !has_engram(l)) fw.site4[layer.hc_attn_fn] = one(kSite4Bytes);
            if (l && gate_fmt(l) == up_fmt(l) && small(gate_fmt(l))) fw.gu[l] = layer.e_gate;
            if (l && small(down_fmt(l))) fw.down[l] = layer.e_down;
        }
        const auto fb0 = alloc_fused(std::ref(rows), on, kLayers);
        BesideOpts beside{};
        struct Extra { uint64_t tmp, done, qd, part, inputs; };
        Extra x0{rows("beside tmp", kBesideTmpBytes), rows("beside done", kBesideDoneBytes),
                 rows("lin qd", kLinQd * 4ull), rows("lin part", uint64_t(kMaxHeads) * kLinRow * 4u),
                 rows("card inputs", sizeof(StepInputs))};
        for (uint32_t l = 0; l < kLayers; ++l) if (is_sparse(l)) beside.tr[l] = one(kBesideTrBytes);
        const auto vr = vocab_range(c).count;
        const uint64_t stride = (uint64_t(head_tiles(vr)) * 4u + 255u) & ~255ull;
        const auto thr = one(kSiteRowsMax * stride);
        HeadSide side{};
        side.q = one(head_side_bytes(vr));
        side.thr = side.q + uint64_t(head_tiles(vr)) * kHeadTile;
        side.w = w.head;
        side.rows = vr;
        RowsExperts experts{one(sizeof(DownList)), one(kDrX), one(kDrBoost), one(kDrPart),
                            one(kRowsDoneBytes), b0.status, one(kGuS64RowsPartBytes), one(kGuS64RowsSyncBytes)};
        const auto closed = one(64);
        En2Buffers en{};
        for (uint64_t& fn : en.fn) fn = rows("engram2 matrices", kSite4Bytes);
        en.own = rows("engram2 product", kEn2BoxBytes);
        en.mix = rows("engram2 mix", kEn2MixBytes);
        en.sync = rows("engram2 sums", kEn2SyncBytes);
        StepBuffers b[kSiteRowsMax];
        far::Buffers f[kSiteRowsMax];
        const auto base_result = one(4096);
        for (uint32_t m = 0; m < 4; ++m) {
            b[m] = rows.row(b0, m);
            b[m].best = base_result + c * 64u + m * 256u;
            f[m] = rows.row(f0, m);
            slots::separate_inbox(f[m], m);
            if (!m) continue;
            const auto start = plan.next[c];
            batch.bind(b[m], f[m], allocate);
            assert(plan.next[c] - start == batch.layout.bytes());
            uint64_t copied = 0, expect = 0;
            assert(batch.layout.walk(batch.result(m).first, c, [&](slots::NativeSpan s) {
                expect += s.bytes;
                return true;
            }));
            batch.snapshot(m, c, b[0], f[0], b[m], f[m], [&](CopyKA op) {
                assert(op.dst >= start && op.src < start && op.src + op.words * 4 <= start);
                assert(op.words > 0 && op.words <= (1u << 20));
                plan.guard.dispatch(c, "vj_hy41_copy", (op.words + 255) / 256, 1, 256, &op, sizeof op);
                copied += op.words * 4;
                ++total_copies;
            });
            assert(copied == expect);
            rejects([&] { batch.snapshot(m, c, b[0], f[0], b[0], f[0], [](CopyKA) { std::abort(); }); });
        }
        std::vector<uint32_t> samples{0u, 129u, 2047u, 2048u, 2071u, 190464u, context - 2u};
        if (context == 262144) for (const auto& group : turns)
            samples.push_back(uint32_t(group.front().tokens.size() - 1));
        for (size_t sample = 0; sample < samples.size(); ++sample) {
            const auto depth = samples[sample];
            std::optional<RawBatch> real;
            if (sample >= 7) real.emplace(4, context, fmt, turns[sample - 7]);
            for (bool fused : {false, true}) {
                if (depth < kTopPositions && fused) continue;
                std::vector<Launch> l[4];
                std::vector<PatchEnt> patch[4];
                std::vector<uint8_t> bar;
                uint32_t pos[4]{};
                const auto build = [&](uint32_t m, uint32_t at, bool serial) {
                    const auto local = far::is_far(at) ? far::near_pos(at) : at;
                    const auto x = rows.row(x0, m);
                    auto bo = beside;
                    bo.tmp = x.tmp;
                    bo.done = x.done;
                    auto fb = rows.row(fb0, m);
                    std::string why;
                    Launch replay{};
                    auto v = fused_arm(on, StepBuilder({c, kCards, local, kLayers, plan.loader.meta.router_scale, 1},
                                         w, b[m], plan.inbox).list, w, fw, b[m], fb, plan.loader.meta.router_scale,
                                         &why, &side, c, &replay);
                    if (v.empty()) throw std::runtime_error("fused arm " + why);
                    assert(q8s_step_patch(v, c, kLayers, Q8sStepOpts{}));
                    assert(beside_patch(v, kLayers, bo));
                    assert(lin_patch(v, kLayers, x.qd, x.part));
                    assert(split_r_step_patch(v, b[m], plan.inbox, c, kLayers, 1, 0, on.split_r2, on.split_r3));
                    for (auto& q : v)
                        if (!std::strcmp(q.x.kernel, "vj_hy41_site4")) assert(site_send_plan(q.x, false));
                    assert(card_inputs_patch(v, b[m].inputs, x.inputs, offsetof(StepInputs, engram)));
                    if (far::is_far(at)) {
                        auto fx = f[m];
                        if (serial) std::copy(std::begin(f0.inbox), std::end(f0.inbox), fx.inbox);
                        const auto err = far::patch(v, w, b[m], fx, c, at, 0, kLayers, fused);
                        if (!err.empty()) throw std::runtime_error(err);
                    }
                    return v;
                };
                for (uint32_t m = 0; m < 4; ++m) {
                    pos[m] = depth >= 190464u ? depth - m * 1337 : depth >= 2048 ? depth + m : depth;
                    if (real) {
                        pos[m] = real->pos(m);
                        const auto& original = turns[sample - 7][m].tokens;
                        const auto& inputs = real->inputs();
                        assert(original.size() == pos[m] + 1 && inputs[m] == original.back());
                        uint64_t e0[4][16], e1[4][16];
                        engram_ids(plan.loader.meta, inputs[m], real->previous(m, 1), real->previous(m, 2), e0);
                        engram_ids(plan.loader.meta, original.back(), original.at(original.size() - 2),
                                   original.at(original.size() - 3), e1);
                        assert(!std::memcmp(e0, e1, sizeof e0));
                    }
                    const auto v = build(m, pos[m], false);
                    for (auto& item : v) {
                        if (!m) bar.push_back(item.barrier);
                        else assert(bar.at(l[m].size()) == item.barrier);
                        l[m].push_back(item.x);
                    }
                    assert(rows_own_thresholds(l[m], thr + m * stride) == 2);
                    build_launch_patch(l[m], patch[m]);
                }
                for (uint32_t reuse : {0u, 1u}) {
                    if ((depth == 2047 || real) && reuse) continue;
                    for (uint32_t m = 0; m < 4; ++m) {
                        uint32_t tag = reuse ? 65530u : 1u, site = 21, ep = 1, se = 1;
                        apply_launch_patch(l[m], patch[m], pos[m] + reuse, tag, site, ep, se);
                        // Independently rebuild the serial list at the current
                        // absolute position with its normal row-zero mailbox.
                        const auto one_row = build(m, pos[m] + reuse, true);
                        std::vector<Launch> reference;
                        for (const auto& one : one_row) reference.push_back(one.x);
                        assert(rows_own_thresholds(reference, thr + m * stride) == 2);
                        std::vector<PatchEnt> scalar_patch;
                        build_launch_patch(reference, scalar_patch);
                        uint32_t ct = reuse ? 65530u : 1u, cs = 21, ce = 1, se2 = 1;
                        apply_launch_patch(reference, scalar_patch, pos[m] + reuse, ct, cs, ce, se2);
                        assert(ct == tag && cs == site && ce == ep && se2 == se);
                        assert(reference.size() == l[m].size());
                        for (size_t i = 0; i < reference.size(); ++i) {
                            const auto& y = l[m][i];
                            auto x = reference[i];
                            const std::string_view kernel = y.kernel;
                            assert(kernel == x.kernel && y.bytes == x.bytes && y.gx == x.gx &&
                                   y.gy == x.gy && y.block == x.block && y.layer == x.layer);
                            if (kernel == "vj_hy41_stripe_scan" || kernel == "vj_hy41_stripe_query") {
                                auto q = args<attn::IndexScanKA>(x);
                                for (auto& tx : q.tx) tx += far::box(m, 0, 0);
                                std::memcpy(x.ka, &q, sizeof q);
                            } else if (kernel == "vj_hy41_far_merge") {
                                auto q = args<attn::IndexMergeKA>(x);
                                for (auto& rx : q.rx) rx += far::box(m, 0, 0);
                                std::memcpy(x.ka, &q, sizeof q);
                            }
                            if (std::memcmp(x.ka, y.ka, x.bytes)) {
                                for (size_t j = 0; j < x.bytes; ++j) if (x.ka[j] != y.ka[j])
                                    std::cerr << " offset=" << j;
                                throw std::runtime_error(std::string("serial descriptor mismatch ") +
                                    x.kernel + " at " + std::to_string(pos[m] + reuse));
                            }
                            ++serial_descriptors;
                            plan.guard.dispatch(c, y.kernel, y.gx, y.gy, y.block, y.ka, y.bytes);
                            ++total_checks;
                        }
                        plan.guard.finish_list(c);
                    }
                    for (uint32_t k = 1; k <= 4; ++k) {
                        RowsOpts opt{true, false, true, true, experts, true, closed, true, true, true, true};
                        opt.relay = opt.rmc = opt.pair = opt.once = opt.rmq = opt.trips = opt.in16 = true;
                        opt.walk = 16;
                        opt.engram3 = &en;
                        opt.independent = true;
                        std::vector<const std::vector<Launch>*> lists;
                        for (uint32_t m = 0; m < k; ++m) lists.push_back(&l[m]);
                        std::string why;
                        std::vector<RowLaunch> out;
                        if (!rows_merge(lists, bar, opt, out, &why)) throw std::runtime_error("merge " + why);
                        std::set<uint64_t> destinations;
                        uint32_t writes = 0, queries = 0, scans = 0, gathers = 0, packed = 0, qks = 0, cores = 0;
                        for (const auto& q : out) {
                            const auto& y = q.x;
                            ++total_launches;
                            symbols.insert(y.kernel);
                            const std::string_view name = y.kernel;
                            const uint32_t m = q.row, layer = y.layer;
                            assert(m < k);
                            const auto p = pos[m] + reuse;
                            if (far::is_far_kernel(y.kernel)) {
                                plan.guard.dispatch(c, y.kernel, y.gx, y.gy, y.block, y.ka, y.bytes);
                                if (name == "vj_hy41_far_query") {
                                    assert(q.rows == k);
                                    const auto a = args<far::QueryKA>(y);
                                    for (uint32_t j = 0; j < k; ++j) assert(a.row[j].tmp == f[j].scan_tmp);
                                    ++queries;
                                    continue;
                                }
                                assert(q.rows == 1 && q.barrier);
                                if (name == "vj_hy41_far_store") {
                                    const auto a = args<far::StoreKA>(y);
                                    assert(a.pos == p && a.rows == 1 && a.keys == b[m].keys[layer]);
                                    assert(a.raw == b[m].raw[layer] && a.screen == b[m].screen[layer]);
                                    ++writes;
                                } else if (name == "vj_hy41_far_pack") {
                                    const auto a = args<far::PackKA>(y);
                                    assert(a.stage == f[m].stage && a.packed == f[m].packed[layer]);
                                    assert(a.row == 0 && a.rows == 1 && a.pos == p);
                                    ++packed;
                                } else if (name == "vj_hy41_stripe_scan") {
                                    const auto a = args<attn::IndexScanKA>(y);
                                    const auto half = (scans / k) % 2;
                                    assert(a.own == p / kPool && a.keys == b[m].keys[layer]);
                                    for (uint32_t j = 0; j < kCards; ++j) if (j != c) {
                                        const auto addr = a.tx[j - (j > c)];
                                        assert(addr == plan.inbox[j] + Plan::far_offset + far::box(m, half, c));
                                        assert(destinations.insert(addr).second);
                                    }
                                    if (++scans % k == 0) destinations.clear();
                                } else if (name == "vj_hy41_far_merge") {
                                    const auto a = args<attn::IndexMergeKA>(y);
                                    const auto half = (scans / k - 1) % 2;
                                    for (uint32_t j = 0; j < kCards; ++j) if (j != c)
                                        assert(a.rx[j - (j > c)] == plan.inbox[c] + Plan::far_offset + far::box(m, half, j));
                                } else if (name == "vj_hy41_far_gather") {
                                    const auto a = args<far::GatherKA>(y);
                                    assert(a.home == b[m].sparse[layer] && a.packed == f[m].packed[layer]);
                                    assert(a.region == f[m].region[layer]);
                                    ++gathers;
                                }
                            } else if (name == "vj_hy41_lin_qk" || name == "vj_hy41_lin_qk_t") {
                                const auto a = args<LinQkKA>(y);
                                assert(q.rows == 1);
                                if (a.sparse && far::is_far(p)) assert(a.cache == f[m].stage && a.pos == p % 4);
                                else assert(a.cache == (a.sparse ? b[m].sparse[layer] : b[m].window[layer]) && a.pos == p);
                                ++qks;
                            } else if (is_lin_core(y.kernel)) {
                                const auto a = args<BesideKA>(y);
                                assert(q.rows == 1);
                                if (a.sparse && far::is_far(p))
                                    assert(a.cache == f[m].region[layer] && !a.store && a.pos == far::near_pos(p));
                                else assert(a.cache == (a.sparse ? b[m].sparse[layer] : b[m].window[layer]) && a.pos == p);
                                ++cores;
                            }
                        }
                        assert(qks == k * kLayers && cores == qks);
                        assert(writes == (far::is_far(depth) ? k * kSparseLayers : 0));
                        assert(writes == scans && writes == gathers && writes == packed);
                        assert(queries == (fused ? kSparseLayers : 0));
                        ++total_graphs;
                    }
                }
            }
        }
        std::cout << "PASS context=" << context << " rank=" << c << " graphs=" << total_graphs << '\n';
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 || std::string_view(argv[2]) != "--turns") return 2;
    std::cout << std::unitbuf;
    state();
    Plan p(argv[1]);
    history(p);
    std::array<std::vector<Case>, 2> turns;
    std::set<std::vector<uint32_t>> distinct;
    for (auto& group : turns) {
        for (unsigned m = 0; m < 4; ++m) {
            uint32_t n = 0;
            if (!std::cin.read(reinterpret_cast<char*>(&n), 4) || n <= kTopPositions || n > 8192)
                throw std::invalid_argument("bad private turn");
            auto& item = group.emplace_back(Case{"coding-" + std::to_string(m), std::vector<uint32_t>(n), 8});
            if (!std::cin.read(reinterpret_cast<char*>(item.tokens.data()), n * sizeof(uint32_t)) ||
                !distinct.insert(item.tokens).second) throw std::invalid_argument("bad independent prompt");
        }
    }
    if (std::cin.peek() != EOF) throw std::invalid_argument("extra turn");
    std::cout << "PASS private prompt stream, distinct=" << distinct.size() << '\n';
    for (uint32_t c : {262144u, 524288u, 1048576u}) graph(p, c, turns);
    std::cout << "PASS host graphs=" << total_graphs << " checked scalar launches=" << total_checks
              << " merged descriptors=" << total_launches << " copy descriptors=" << total_copies << '\n';
    std::cout << "PASS independent scalar reference descriptors=" << serial_descriptors << '\n';
    for (auto& s : symbols) std::cout << "KERNEL " << s << '\n';
}
