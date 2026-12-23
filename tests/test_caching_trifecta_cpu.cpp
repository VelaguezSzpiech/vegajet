// SPDX-License-Identifier: AGPL-3.0-only
// Caching trifecta hardening (offline CPU only: no device node, no GPU queue).
//
// (a) Prefix KV cache (core/prefix_cache_12g)
//     * multi-turn partial hit: longest 128-token chunk prefix + <=128-token SWA replay + seamless continuation,
//       bit-exact (tokens, every draft proposal, every accept count, committed state bytes) against an uncached run;
//     * MTP/DSpark verify rollback right after a cached restore (SWA ring undo, circular undo snapshots, compressor
//       pools, DSpark committed-window seed) is 100% bit-exact vs the uncached decode;
//     * the Engram n-gram planner history is seeded on restore (the stale-history bug is reproduced, then fixed);
//     * persistent NVMe spill: checksummed records reload across a process restart, corrupted records are rejected,
//       namespaces are isolated, the disk budget is enforced, and a restore from a reloaded cache stays bit-exact;
//     * decode-side (opt-in) late anchors resume mid-chunk exactly;
//     * W83: the exact live 40L geometry (54 regions: win=43 cmp=4 ikey=4 pool=3) on a TP=3 device runs
//       TURN_A_COLD -> TURN_B_PARTIAL_HIT -> TURN_A_FULL_HIT (+ DSpark/MTP rollback on the first verify after the
//       restore, NVMe reload after a restart, VmSwap == 0) bit-exact; injected sharded-state / lost-upload faults
//       reproduce silent divergence without the single-copy guard and stay exact with it.
// (b) Engram LRU: joint host-RAM budget (12 GiB prefix + 8 GiB Engram on the 62 GiB rig), RowLru footprint cap and
//     single-copy probe, real HashPlanner seed parity, EngramHost 100%-hit steps are ready at submit time (zero I/O,
//     zero syscalls) so the engine takes the unified single submission (M=1 step_ready, verify batch_ready).
// (c) AQL template cache (core/kfd_runtime): DSpark 55-packet proposal reuse=1 on every steady-state step while M=1
//     token templates and verify widths M=2..6 interleave (task-1495), all verify widths resident at once with
//     reuse=1 and bit-exact kernargs (task-1506), the legacy 2048-slot pool reproduces both regressions, and the
//     host template LRU (core/ds41_verify_cache) never evicts across widths.
#include "core/ds41_verify_cache.hpp"
#include "core/host_cache_budget.hpp"
#include "core/kfd_aql.hpp"
#include "core/kfd_device.hpp"
#include "core/prefix_cache_12g.hpp"
#include "core/vj_engram_iouring.hpp"
#include "core/vj_engram_prefill_cache.hpp"
#include "core/vm_ds41_engram_host.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {
int fails = 0;
#define CHECK(c)                                                               \
    do {                                                                       \
        if (!(c)) {                                                            \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);           \
            ++fails;                                                           \
        }                                                                      \
    } while (0)

inline uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}
}  // namespace

// =====================================================================================================================
// (a) Prefix cache: DS4.1-shaped byte emulator
// =====================================================================================================================
namespace prefixemu {
using namespace vegajet::prefix12g;

// Geometry: 2 backbone SWA rings + the DSpark draft layer's ring (128 slots each), one ratio-2 KV source
// (cmp + ikey rows + 2-slot compressor pool) and one ratio-1 source (cmp + ikey, no pool). Context 4096.
constexpr uint32_t kCtx = 4096, kRow = 16, kV = 3;  // tiny vocab: drafts are accepted / rejected often
constexpr size_t kWin0 = 0, kWin1 = 1, kDraftWin = 2, kCmp2 = 3, kIkey2 = 4, kPool2 = 5, kCmp1 = 6, kIkey1 = 7;

Layout layout() {
    Layout L;
    for (uint32_t l : {0u, 1u, 99u}) {
        RegionSpec w;
        w.kind = RegionKind::Window;
        w.layer = l;
        w.win_slots = 128;
        w.bytes = 128ull * kRow;
        L.regions.push_back(w);
    }
    RegionSpec c2{RegionKind::Cmp, 2, 2, kRow, 0, uint64_t(kCtx / 2) * kRow};
    RegionSpec i2{RegionKind::Ikey, 2, 2, 8, 0, uint64_t(kCtx / 2) * 8};
    RegionSpec p2{RegionKind::Pool, 2, 2, 0, 0, 2ull * kRow};
    RegionSpec c1{RegionKind::Cmp, 3, 1, kRow, 0, uint64_t(kCtx) * kRow};
    RegionSpec i1{RegionKind::Ikey, 3, 1, 8, 0, uint64_t(kCtx) * 8};
    L.regions.insert(L.regions.end(), {c2, i2, p2, c1, i1});
    return L;
}

struct Device {
    std::vector<std::vector<uint8_t>> reg;
    explicit Device(const Layout& L) {
        for (const auto& r : L.regions) reg.emplace_back(size_t(r.bytes), uint8_t(0));
    }
    StateIO io() {
        StateIO s;
        s.read = [this](size_t ri, uint64_t off, uint8_t* dst, size_t n, std::string* why) {
            if (ri >= reg.size() || off + n > reg[ri].size()) { if (why) *why = "oob read"; return false; }
            std::memcpy(dst, reg[ri].data() + off, n);
            return true;
        };
        s.write = [this](size_t ri, uint64_t off, const uint8_t* src, size_t n, std::string* why) {
            if (ri >= reg.size() || off + n > reg[ri].size()) { if (why) *why = "oob write"; return false; }
            std::memcpy(reg[ri].data() + off, src, n);
            ++writes;
            return true;
        };
        return s;
    }
    void reset() {  // reset_sequence(): every persistent KV region is zeroed
        for (auto& r : reg) std::fill(r.begin(), r.end(), uint8_t(0));
    }
    uint64_t writes = 0;
};

// Host-side per-sequence state that is NOT device KV: the DSpark committed window and the Engram n-gram planner
// history. The planner history is process-global and position-addressed, exactly like vj::HashPlanner::cache_
// (never reset between requests; positions are overwritten as a request plans them).
struct DsparkWindow {
    uint32_t end = 0;
    int32_t consumed = -1, predicted = -1;
    bool ready(uint32_t pos) const { return pos > 0 && end == pos && predicted >= 0; }
};
struct Host {
    std::vector<int32_t> ngram_hist = std::vector<int32_t>(kCtx, 0);
};

uint64_t digest(const std::vector<uint8_t>& v, size_t off, size_t n, uint64_t h) {
    for (size_t i = off; i < off + n; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, v.data() + i, std::min<size_t>(8, off + n - i));
        h = mix(h ^ w);
    }
    return h;
}
void put_row(std::vector<uint8_t>& v, size_t off, size_t n, uint64_t seed) {
    for (size_t i = 0; i < n; i += 8) {
        const uint64_t w = mix(seed + i);
        std::memcpy(v.data() + off + i, &w, std::min<size_t>(8, n - i));
    }
}

// One target forward row at position p (decode M=1, a prefill row, or one verify row). Reads only causal state:
// both SWA rings (all slots: slots of positions >= p hold either older rows or rejected-and-undone bytes),
// completed compressed rows [0, p / ratio), the Engram n-gram of (p-2, p-1, p), and writes ring slot p % 128,
// the ratio-2 compressor pool slot / completed row and the ratio-1 row. Returns the greedy next token.
struct RowOut { int32_t next; uint64_t h; };
RowOut target_row(Device& d, Host& host, int32_t tok, uint32_t p, bool write_draft_ring) {
    host.ngram_hist[p] = tok;  // planner writes its history slot before hashing (HashPlanner::plan)
    const int32_t a = p >= 1 ? host.ngram_hist[p - 1] : -7, b = p >= 2 ? host.ngram_hist[p - 2] : -9;
    const uint64_t engram = mix(uint64_t(uint32_t(tok)) * 31u ^ uint64_t(uint32_t(a)) * 1009u ^ uint64_t(uint32_t(b)) * 7919u);
    // Layer 0 KV row of this token, written into its ring slot BEFORE attention reads the window [p-127, p]
    // (slot p % 128 held position p-128, which is outside the window: never read).
    const size_t slot = size_t(p % 128) * kRow;
    const uint64_t kv0 = mix(engram ^ (uint64_t(p) << 32) ^ uint32_t(tok));
    put_row(d.reg[kWin0], slot, kRow, kv0);
    uint64_t h = digest(d.reg[kWin0], 0, d.reg[kWin0].size(), kv0);
    h = digest(d.reg[kCmp2], 0, size_t(p / 2) * kRow, h);
    h = digest(d.reg[kIkey2], 0, size_t(p / 2) * 8, h);
    // Layer 1 KV depends on layer 0's attention output; then layer 1 attends over its own window.
    put_row(d.reg[kWin1], slot, kRow, h ^ 0x22);
    h = digest(d.reg[kWin1], 0, d.reg[kWin1].size(), h);
    h = digest(d.reg[kCmp1], 0, size_t(p) * kRow, h);
    if (write_draft_ring) put_row(d.reg[kDraftWin], slot, kRow, h ^ 0x33);
    put_row(d.reg[kPool2], size_t(p % 2) * kRow, kRow, h ^ 0x44);
    if (p % 2 == 1) {  // group complete: compress the two pool slots into row p/2
        const uint64_t g = digest(d.reg[kPool2], 0, 2 * kRow, 0x55);
        put_row(d.reg[kCmp2], size_t(p / 2) * kRow, kRow, g);
        put_row(d.reg[kIkey2], size_t(p / 2) * 8, 8, g ^ 0x66);
    }
    put_row(d.reg[kCmp1], size_t(p) * kRow, kRow, h ^ 0x77);
    put_row(d.reg[kIkey1], size_t(p) * 8, 8, h ^ 0x88);
    return {int32_t(h % kV), h};
}

// DSpark proposal: reads the draft layer's committed ring + the committed window (consumed / predicted tokens).
std::vector<int32_t> dspark_propose(const Device& d, const DsparkWindow& w, uint32_t K) {
    uint64_t h = digest(d.reg[kDraftWin], 0, d.reg[kDraftWin].size(), mix(uint64_t(uint32_t(w.consumed)) ^ (uint64_t(w.end) << 20)));
    std::vector<int32_t> out(K);
    int32_t prev = w.predicted;
    for (uint32_t j = 0; j < K; ++j) {
        h = mix(h ^ uint64_t(uint32_t(prev)) ^ (uint64_t(j) << 40));
        out[j] = int32_t((h >> 17) % kV);
        prev = out[j];
    }
    return out;
}

struct Trace {
    std::vector<int32_t> tokens;                        // emitted tokens
    std::vector<std::vector<int32_t>> proposals;        // every DSpark proposal (in order)
    std::vector<uint32_t> accepts;                      // accepted drafts of every verify
    std::vector<uint32_t> verify_pos;                   // pos0 of every verify
    uint32_t rollbacks = 0;                             // verifies that rejected >= 1 draft (undo ran)
    uint32_t first_rollback_pos = 0;
};

struct Session {
    const Layout& L;
    Device& dev;
    Host& host;
    PrefixCache* cache = nullptr;
    bool dspark = true;
    bool seed_engram_on_restore = true;
    bool seed_dspark_on_restore = true;
    bool decode_capture = false;
    uint32_t K = 3;
    DsparkWindow win{};
    RestorePlan last_plan{};
    uint32_t prefix_start = 0;

    uint32_t anchor_flags(uint32_t pos) const { return (dspark && pos > 0 && win.end == pos) ? kAnchorDsparkSeeded : 0u; }

    // VmEngine::step(): contiguous DSpark window seeding around one target row.
    int32_t step(int32_t tok, uint32_t pos, bool need_logits) {
        const bool contiguous = pos == 0 || win.end == pos;
        win = {};
        const RowOut o = target_row(dev, host, tok, pos, dspark && contiguous);
        if (dspark && contiguous) win = {pos + 1, tok, need_logits ? o.next : -1};
        return o.next;
    }

    // VmEngine::prefill_batch() serial path + prefix cache hooks.
    int32_t prefill(const std::vector<int32_t>& prompt, uint32_t* pos) {
        *pos = 0;
        prefix_start = 0;
        last_plan = {};
        if (cache) {
            StateIO io = dev.io();
            RestorePlan plan;
            std::string why;
            const bool ok = cache->restore(prompt.data(), uint32_t(prompt.size()), io,
                                           [&](std::string*) { dev.reset(); win = {}; return true; }, &plan, &why);
            if (ok && plan.anchor_tokens > 0) {
                const ResumePoint rp = resume_after_restore(plan, prompt.data(), uint32_t(prompt.size()),
                                                            dspark && seed_dspark_on_restore);
                prefix_start = rp.prefix_start;
                if (rp.seed_dspark) win = {rp.dspark_end, rp.dspark_consumed, -1};
                if (seed_engram_on_restore)
                    for (uint32_t i = 0; i < prefix_start; ++i) host.ngram_hist[i] = prompt[i];
                last_plan = plan;
            } else {
                dev.reset();
                win = {};
            }
        } else {
            dev.reset();
            win = {};
        }
        *pos = prefix_start;
        int32_t next = -1;
        for (size_t i = prefix_start; i < prompt.size(); ++i) {
            next = step(prompt[i], (*pos)++, i + 1 == prompt.size());
            if (cache && *pos % kChunkTokens == 0) {
                StateIO io = dev.io();
                std::string why;
                cache->save_chunk(prompt.data(), uint32_t(prompt.size()), *pos - kChunkTokens, io, true, &why,
                                  anchor_flags(*pos));
            }
        }
        return next;
    }

    // Greedy decode with DSpark verify (M = 1 + K rows) and ds41_undo-style circular rollback.
    Trace generate(const std::vector<int32_t>& prompt, uint32_t max_tokens, std::vector<int32_t>* seq_out = nullptr) {
        Trace t;
        uint32_t pos = 0;
        int32_t next = prefill(prompt, &pos);
        std::vector<int32_t> seq = prompt;
        uint32_t pc_last = pos;
        auto capture = [&]() {
            if (!cache || !decode_capture || !decode_capture_due(pc_last, pos) || seq.size() < pos) return;
            StateIO io = dev.io();
            std::string why;
            cache->save_committed(seq.data(), pos, io, anchor_flags(pos), &why);
            pc_last = pos;
        };
        while (t.tokens.size() < max_tokens) {
            capture();
            t.tokens.push_back(next);
            seq.push_back(next);
            if (t.tokens.size() >= max_tokens) break;
            if (dspark && win.ready(pos)) {
                const std::vector<int32_t> draft = dspark_propose(dev, win, K);
                t.proposals.push_back(draft);
                // Undo snapshot of every circular slot a verify row writes (ds41_undo): SWA + draft rings and the
                // compressor pool slot, taken just before that row writes, restored in reverse row order (pool slots
                // of rows j and j+2 alias: a rejected row j+2 must not leave committed row j's pool entry clobbered).
                const uint32_t M = 1 + K, pos0 = pos;
                std::vector<std::array<uint8_t, kRow * 4>> undo(M);
                const DsparkWindow prior = win;
                win = {};
                std::vector<int32_t> rows{next};
                rows.insert(rows.end(), draft.begin(), draft.end());
                std::vector<int32_t> outs(M);
                for (uint32_t j = 0; j < M; ++j) {
                    for (size_t r = 0; r < 3; ++r)
                        std::memcpy(undo[j].data() + r * kRow, dev.reg[r].data() + size_t((pos0 + j) % 128) * kRow, kRow);
                    std::memcpy(undo[j].data() + 3 * kRow, dev.reg[kPool2].data() + size_t((pos0 + j) % 2) * kRow, kRow);
                    outs[j] = target_row(dev, host, rows[j], pos0 + j, true).next;
                }
                uint32_t acc = 0;
                while (acc < K && draft[acc] == outs[acc]) ++acc;
                for (uint32_t j = M; j-- > acc + 1;) {  // rollback: rejected rows' circular slots, newest first
                    for (size_t r = 0; r < 3; ++r)
                        std::memcpy(dev.reg[r].data() + size_t((pos0 + j) % 128) * kRow, undo[j].data() + r * kRow, kRow);
                    std::memcpy(dev.reg[kPool2].data() + size_t((pos0 + j) % 2) * kRow, undo[j].data() + 3 * kRow, kRow);
                }
                if (acc < K) {
                    if (!t.rollbacks) t.first_rollback_pos = pos0;
                    ++t.rollbacks;
                }
                win = prior.end == pos0 ? DsparkWindow{pos0 + acc + 1, acc ? draft[acc - 1] : next, outs[acc]} : DsparkWindow{};
                t.accepts.push_back(acc);
                t.verify_pos.push_back(pos0);
                pos += 1 + acc;
                for (uint32_t j = 0; j < acc && t.tokens.size() < max_tokens; ++j) {
                    t.tokens.push_back(draft[j]);
                    seq.push_back(draft[j]);
                }
                next = outs[acc];
            } else {
                next = step(next, pos++, true);
            }
        }
        capture();
        if (seq_out) *seq_out = seq;
        return t;
    }
};

std::vector<int32_t> make_tokens(uint32_t n, uint64_t seed) {
    std::vector<int32_t> v(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = int32_t(mix(seed + i) % kV);
    return v;
}

// Committed device state [0, P): rings, completed compressed rows, ratio-1 rows. (Pool slots of positions >= P and
// rows beyond P may hold rejected speculative bytes; they are never read before being rewritten.)
bool committed_equal(const Device& a, const Device& b, uint32_t P, bool include_draft_ring) {
    for (size_t r : {kWin0, kWin1}) if (a.reg[r] != b.reg[r]) return false;
    if (include_draft_ring && a.reg[kDraftWin] != b.reg[kDraftWin]) return false;
    auto prefix_eq = [&](size_t r, size_t n) { return std::memcmp(a.reg[r].data(), b.reg[r].data(), n) == 0; };
    return prefix_eq(kCmp2, size_t(P / 2) * kRow) && prefix_eq(kIkey2, size_t(P / 2) * 8) &&
           prefix_eq(kCmp1, size_t(P) * kRow) && prefix_eq(kIkey1, size_t(P) * 8);
}

PersistOptions persist(const std::string& tag, bool load) {
    PersistOptions po;
    po.namespace_tag = tag;
    po.disk_cap_bytes = 256ull << 20;
    po.disk_free_reserve_bytes = 0;  // tiny records; never depend on the build volume's free space
    po.load_existing = load;
    po.async_writer = true;
    return po;
}

void run_multiturn(const std::filesystem::path& dir) {
    const Layout L = layout();
    std::string err;
    CHECK(L.validate(&err));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    const std::vector<int32_t> turn1 = make_tokens(700, 0xA11CE);   // 5 full chunks + 60 tokens
    const std::vector<int32_t> unrelated = make_tokens(900, 0xBADD);  // pollutes the Engram history beyond 700
    uint64_t trace_digest = 0;

    // ---- process 1: turn 1 + an unrelated request (cache written through to NVMe)
    std::vector<int32_t> turn2;
    {
        Device dev(L);
        Host host;
        PrefixCache cache(L, kHardCapBytes, dir.string(), persist("emu-ds41", false));
        CHECK(cache.persistent());
        Session s{L, dev, host, &cache};
        std::vector<int32_t> seq1;
        const Trace t1 = s.generate(turn1, 160, &seq1);
        CHECK(t1.tokens.size() == 160u && !t1.accepts.empty());
        // Turn 2 = turn-1 prompt + assistant answer + a new user message (chat-template shaped).
        turn2 = seq1;
        const auto user = make_tokens(90, 0xC0DE);
        turn2.insert(turn2.end(), user.begin(), user.end());
        Session x{L, dev, host, &cache};
        (void)x.generate(unrelated, 20);
        cache.flush();
        const Stats st = cache.stats();
        CHECK(st.saved_chunks >= 5u + 7u && st.persisted_records >= 10u);
        CHECK(cache.check_invariants());
    }   // process exit: RAM dropped, records stay on NVMe

    // ---- uncached reference of turn 2 (fresh process, no cache)
    Device ref_dev(L);
    Host ref_host;
    Session ref{L, ref_dev, ref_host, nullptr};
    std::vector<int32_t> ref_seq;
    const Trace ref_t = ref.generate(turn2, 200, &ref_seq);
    for (auto v : ref_t.tokens) trace_digest = mix(trace_digest ^ uint64_t(uint32_t(v)));

    // ---- process 2: restart, reload the persistent records, then serve turn 2 from the cache
    {
        Device dev(L);
        Host host;
        // Pollute the process-global Engram history like a previous unrelated request would.
        Session warm{L, dev, host, nullptr};
        (void)warm.generate(unrelated, 4);
        PrefixCache cache(L, kHardCapBytes, dir.string(), persist("emu-ds41", true));
        const Stats boot = cache.stats();
        CHECK(boot.loaded_records >= 10u && boot.checksum_failures == 0u);
        CHECK(cache.check_invariants());
        Session s{L, dev, host, &cache};
        std::vector<int32_t> seq;
        const Trace t = s.generate(turn2, 200, &seq);
        // Partial hit: the longest 128-token chunk prefix of turn 2 that has an anchor = the turn-1 prompt chunks.
        CHECK(s.last_plan.anchor_tokens == 640u && s.last_plan.anchor_chunks == 5u);
        CHECK(s.last_plan.matched_tokens >= 640u && s.prefix_start == 640u);
        CHECK(s.last_plan.anchor_flags & kAnchorDsparkSeeded);
        CHECK(cache.stats().spill_reads >= 1u);  // rows came back from NVMe after the restart
        // Restore writes are coalesced: one write per compressed region for all 5 chunks + rings + pool.
        CHECK(s.last_plan.write_calls == 4u + 4u);
        // Seamless continuation, bit-exact: tokens, every proposal, every accept count, verify positions.
        CHECK(t.tokens == ref_t.tokens);
        CHECK(t.accepts == ref_t.accepts && t.verify_pos == ref_t.verify_pos && t.proposals == ref_t.proposals);
        CHECK(t.rollbacks > 0u && t.rollbacks == ref_t.rollbacks);
        CHECK(committed_equal(dev, ref_dev, uint32_t(seq.size()) - 1u, true));
        std::printf("prefix multi-turn: turn2=%zu tok, restored %u tok from NVMe after restart (%u writes), "
                    "replayed %zu, %zu verifies (%u rollbacks, first at pos %u) bit-exact vs uncached\n",
                    turn2.size(), s.last_plan.anchor_tokens, s.last_plan.write_calls, turn2.size() - s.prefix_start,
                    t.accepts.size(), t.rollbacks, t.first_rollback_pos);
    }

    // ---- rollback immediately after a restore: full-prompt hit, the very first decode step is a verify
    {
        const std::vector<int32_t> p = make_tokens(768, 0xFEED);  // 6 full chunks: exact anchor at N
        Device d0(L);
        Host h0;
        PrefixCache cache(L, kHardCapBytes, "", {});
        Session warm{L, d0, h0, &cache};
        (void)warm.generate(p, 1);
        Device rd(L);
        Host rh;
        Session r0{L, rd, rh, nullptr};
        const Trace ref_full = r0.generate(p, 64);
        Device cd(L);
        Host ch;
        Session c{L, cd, ch, &cache};
        const Trace got = c.generate(p, 64);
        CHECK(c.last_plan.anchor_tokens == 768u && c.prefix_start == 767u);  // full hit re-runs N-1 for the logits
        CHECK(!got.verify_pos.empty() && got.verify_pos.front() == 768u);  // the first decode step is a DSpark verify
        CHECK(got.tokens == ref_full.tokens && got.accepts == ref_full.accepts && got.proposals == ref_full.proposals);
        CHECK(got.rollbacks == ref_full.rollbacks && got.rollbacks > 0u);
        CHECK(committed_equal(cd, rd, 768u + 32u, true));
    }

    // ---- unseeded variant (anchor without kAnchorDsparkSeeded): DSpark idles, tokens stay lossless
    {
        PrefixCache cache(L, kHardCapBytes, dir.string(), persist("emu-ds41", true));
        Device dev(L);
        Host host;
        Session s{L, dev, host, &cache};
        s.seed_dspark_on_restore = false;
        const Trace t = s.generate(turn2, 200);
        CHECK(t.tokens == ref_t.tokens);              // greedy verify is lossless either way
        CHECK(t.accepts.empty());                     // never re-seeded: no stale-window proposal ever ran
    }

    // ---- Engram n-gram history bug (pre-fix behaviour): restore without seeding the planner history
    {
        PrefixCache cache(L, kHardCapBytes, dir.string(), persist("emu-ds41", true));
        Device dev(L);
        Host host;
        Session warm{L, dev, host, nullptr};
        (void)warm.generate(unrelated, 4);  // history [0, 900) now holds the unrelated request's tokens
        Session s{L, dev, host, &cache};
        s.seed_engram_on_restore = false;
        const Trace t = s.generate(turn2, 200);
        CHECK(t.tokens != ref_t.tokens);  // the stale lookback changes the first replayed Engram rows
        std::printf("prefix engram-history: unseeded restore diverges from uncached (bug reproduced); seeded restore "
                    "is bit-exact (fixed)\n");
    }

    // ---- integrity: a corrupted record is rejected, the cache never serves it
    {
        std::string ns;
        {
            PrefixCache cache(L, kHardCapBytes, dir.string(), persist("emu-ds41", true));
            ns = cache.spill_dir();
        }
        // Flip one payload byte in the deepest chunk record of the turn-1 chain.
        std::vector<std::filesystem::path> recs;
        for (const auto& de : std::filesystem::directory_iterator(ns, ec))
            if (de.path().extension() == ".vjc") recs.push_back(de.path());
        CHECK(!recs.empty());
        uint32_t flipped = 0;
        for (const auto& pth : recs) {  // corrupt every chunk record (deterministic regardless of naming)
            std::fstream f(pth, std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(128 + 128 * 4 + 5);
            char c = 0;
            f.read(&c, 1);
            c ^= 0x5a;
            f.seekp(128 + 128 * 4 + 5);
            f.write(&c, 1);
            ++flipped;
        }
        PrefixCache cache(L, kHardCapBytes, dir.string(), persist("emu-ds41", true));
        Device dev(L);
        Host host;
        Session s{L, dev, host, &cache};
        const Trace t = s.generate(turn2, 200);
        CHECK(cache.stats().checksum_failures >= 1u);
        CHECK(s.last_plan.anchor_tokens == 0u);  // corrupted chain dropped: full prefill from 0
        CHECK(t.tokens == ref_t.tokens);          // still correct
        CHECK(cache.check_invariants());
        std::printf("prefix integrity: %u corrupted records detected by checksum (%llu failures), restore fell back "
                    "to a full prefill, output unchanged\n", flipped,
                    static_cast<unsigned long long>(cache.stats().checksum_failures));
    }

    // ---- namespace isolation: another model/plan tag never sees these records
    {
        PrefixCache other(L, kHardCapBytes, dir.string(), persist("other-pack", true));
        CHECK(other.stats().loaded_records == 0u);
        CHECK(other.match(turn2.data(), uint32_t(turn2.size())).chunks == 0u);
    }
    (void)trace_digest;
    std::filesystem::remove_all(dir, ec);
}

void run_decode_capture() {
    // Opt-in decode-side capture: a late anchor at the first committed position past each boundary resumes
    // mid-chunk (P > E) with the tail rows restored. Bit-exact here because the emulator's verify rows are
    // path-invariant (the property the engine must still prove on silicon before enabling it by default).
    const Layout L = layout();
    // Pick the first seed whose decode crosses its last boundary mid-verify (P > E): deterministic.
    std::unique_ptr<PrefixCache> cache_ptr;
    std::vector<int32_t> seq;
    for (uint64_t seed = 0x7777; seed < 0x7777 + 16; ++seed) {
        cache_ptr = std::make_unique<PrefixCache>(L, kHardCapBytes, "", PersistOptions{});
        Device d(L);
        Host h;
        Session s{L, d, h, cache_ptr.get()};
        s.decode_capture = true;
        seq.clear();
        (void)s.generate(make_tokens(300, seed), 260, &seq);
        const uint32_t last_e = uint32_t(seq.size() - 1) / 128u * 128u;
        Match m = cache_ptr->match(seq.data(), last_e);
        (void)m;
        if (cache_ptr->stats().saved_late_anchors >= 1u) {
            // the deepest anchor must be the late one for this check to be meaningful
            RestorePlan probe;
            Device pd(L);
            StateIO pio = pd.io();
            std::string w;
            cache_ptr->restore(seq.data(), uint32_t(seq.size()), pio, nullptr, &probe, &w);
            if (probe.anchor_tokens % 128u != 0u) break;
        }
    }
    PrefixCache& cache = *cache_ptr;
    CHECK(cache.stats().saved_late_anchors >= 1u);
    auto turn2 = seq;
    const auto more = make_tokens(50, 0x8888);
    turn2.insert(turn2.end(), more.begin(), more.end());
    Device rd(L);
    Host rh;
    Session ref{L, rd, rh, nullptr};
    const Trace rt = ref.generate(turn2, 80);
    Device cd(L);
    Host chh;
    Session c{L, cd, chh, &cache};
    const Trace ct = c.generate(turn2, 80);
    CHECK(c.last_plan.anchor_tokens > 384u && c.last_plan.anchor_tokens % 128u != 0u);  // late anchor inside a chunk
    CHECK(ct.tokens == rt.tokens && ct.proposals == rt.proposals && ct.accepts == rt.accepts);
    CHECK(cache.check_invariants());
    std::printf("prefix decode capture (opt-in): late anchor at %u (chunk %u), resumed mid-chunk bit-exact\n",
                c.last_plan.anchor_tokens, c.last_plan.anchor_chunks);
}

void run_disk_budget(const std::filesystem::path& dir) {
    const Layout L = layout();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    PersistOptions po = persist("budget", false);
    po.async_writer = false;
    po.disk_cap_bytes = 64ull << 10;  // ~ 9 chunk records
    PrefixCache cache(L, kHardCapBytes, dir.string(), po);
    Device d(L);
    StateIO io = d.io();
    std::string why;
    for (int k = 0; k < 6; ++k) {
        const auto p = make_tokens(512, 100 + k);
        for (uint32_t off = 0; off < 512; off += 128) CHECK(cache.save_chunk(p.data(), 512, off, io, true, &why));
    }
    const Stats st = cache.stats();
    CHECK(st.disk_bytes <= st.disk_cap_bytes && st.disk_evictions > 0u);
    CHECK(cache.check_invariants());
    // RAM-only when the volume has no headroom.
    CHECK(effective_disk_cap(kDefaultDiskCapBytes, 2ull * kGiB, 0, kDiskFreeReserveBytes) == 0u);
    std::printf("prefix disk budget: %llu B on disk <= cap %llu B (%llu disk evictions)\n",
                static_cast<unsigned long long>(st.disk_bytes), static_cast<unsigned long long>(st.disk_cap_bytes),
                static_cast<unsigned long long>(st.disk_evictions));
    std::filesystem::remove_all(dir, ec);
}
}  // namespace prefixemu

// =====================================================================================================================
// (b) Engram LRU budget + zero-sync hit path
// =====================================================================================================================
namespace engramtest {
using namespace vegajet;

void budget() {
    namespace hc = hostcache;
    const uint64_t G = hc::kGiB;
    // 62 GiB DS4.1 rig, ~50 GiB available after pinned staging: 12 GiB prefix + 8 GiB Engram = 20 GiB (< 36 GiB).
    hc::Budget b = hc::plan_budget({62 * G, 50 * G}, 12 * G, -1);
    CHECK(b.prefix_bytes == 12 * G && b.engram_bytes == 8 * G);
    CHECK(b.prefix_bytes + b.engram_bytes <= 36 * G && b.caches_total <= 24 * G);
    // Tight host: the joint split shrinks both caches instead of swapping.
    b = hc::plan_budget({32 * G, 20 * G}, 12 * G, -1);
    CHECK(b.caches_total == 12 * G && b.prefix_bytes + b.engram_bytes <= 12 * G + hc::kEngramFloor);
    b = hc::plan_budget({16 * G, 6 * G}, 12 * G, -1);  // no headroom: prefix off, Engram keeps its 64 MiB floor
    CHECK(b.prefix_bytes == 0u && b.engram_bytes == hc::kEngramFloor);
    // Explicit overrides.
    CHECK(hc::parse_engram_lru_gib(nullptr) == -1 && hc::parse_engram_lru_gib("x") == -1);
    CHECK(hc::parse_engram_lru_gib("0") == 0 && hc::parse_engram_lru_gib("4") == int64_t(4 * G));
    CHECK(hc::parse_engram_lru_gib("99") == int64_t(hc::kEngramHardMax));
    b = hc::plan_budget({62 * G, 50 * G}, 12 * G, hc::parse_engram_lru_gib("10"));
    CHECK(b.engram_explicit && b.engram_bytes == 10 * G);
    std::printf("engram budget: 62 GiB host -> %s\n", hc::describe(hc::plan_budget({62 * G, 50 * G}, 12 * G, -1)).c_str());
}

void row_lru_cap() {
    vj::RowLru lru;
    const size_t row = 264, cap = size_t(1) << 20;
    CHECK(lru.init(cap, row, 8, true));
    const size_t entries = lru.capacity_entries();
    CHECK(entries * lru.bytes_per_entry() <= cap && entries > 0);
    std::vector<uint8_t> buf(row), out(row);
    for (uint32_t k = 0; k < 3 * entries; ++k) {
        std::memset(buf.data(), int(k & 0xff), row);
        lru.put((uint64_t(k & 1) << 32) | k, buf.data());
    }
    CHECK(lru.size() <= entries && lru.evictions() > 0);
    // contains(): residency probe without copy or promotion; get() then copies once.
    const uint64_t last = (uint64_t((3 * entries - 1) & 1) << 32) | uint32_t(3 * entries - 1);
    CHECK(lru.contains(last) && !lru.contains(0));
    CHECK(lru.get(last, out.data()) && out[0] == uint8_t((3 * entries - 1) & 0xff));
}

std::string find_tables() {
    const std::string self = __FILE__;
    const size_t slash = self.find_last_of('/');
    std::vector<std::string> c;
    if (slash != std::string::npos) c.push_back(self.substr(0, slash) + "/data/engram_hash_tables.bin");
    c.insert(c.end(), {"tests/data/engram_hash_tables.bin", "../tests/data/engram_hash_tables.bin",
                       "../../tests/data/engram_hash_tables.bin"});
    for (const auto& p : c) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) return p;
    }
    return {};
}

void planner_seed(const std::string& tables_path) {
    vj::HashTables t;
    std::string err;
    CHECK(t.load(tables_path, &err));
    const size_t per = size_t(t.n_layers()) * t.n_hash_cols();
    std::vector<uint32_t> prompt(300), other(300);
    for (uint32_t i = 0; i < 300; ++i) {
        prompt[i] = 1000u + (i * 37u) % 5000u;
        other[i] = 9000u + (i * 11u) % 3000u;
    }
    const size_t P = 256;  // restored prefix
    vj::HashPlanner fresh, stale, seeded;
    CHECK(fresh.init(t, 4096, &err) && stale.init(t, 4096, &err) && seeded.init(t, 4096, &err));
    std::vector<uint32_t> ref(300 * per), a(44 * per), b(44 * per), scratch(300 * per);
    fresh.plan(prompt.data(), 300, 0, nullptr, ref.data());
    stale.plan(other.data(), 300, 0, nullptr, scratch.data());   // a previous, unrelated request
    seeded.plan(other.data(), 300, 0, nullptr, scratch.data());
    seeded.seed(prompt.data(), P, 0, nullptr);                   // prefix-cache restore of prompt[0, 256)
    stale.plan(prompt.data() + P, 44, P, nullptr, a.data());
    seeded.plan(prompt.data() + P, 44, P, nullptr, b.data());
    CHECK(std::memcmp(b.data(), ref.data() + P * per, b.size() * 4) == 0);  // fixed: identical to uncached
    CHECK(std::memcmp(a.data(), ref.data() + P * per, a.size() * 4) != 0);  // bug: stale n-gram lookback
}

uint8_t pat(uint64_t o) {
    uint64_t h = o * 0x9E3779B97F4A7C15ull;
    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
    return uint8_t(h);
}

void host_hit_path(const std::string& tables_path) {
    using namespace vegajet::vmds41;
    vj::HashTables tables;
    std::string err;
    CHECK(tables.load(tables_path, &err));
    const uint64_t N = 2048, HDR = 4096 + 40;
    const uint64_t w1 = HDR, s1 = w1 + N * 256, w14 = s1 + N * 8, s14 = w14 + N * 256, total = s14 + N * 8;
    const std::string tmp = "vj_trifecta_engram_" + std::to_string(long(::getpid())) + ".bin";
    {
        std::vector<uint8_t> bytes(total);
        for (uint64_t i = 0; i < total; ++i) bytes[i] = pat(i);
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        CHECK(f && std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
        if (f) std::fclose(f);
    }
    const uint64_t wo[2] = {w1, w14}, so[2] = {s1, s14};
    std::vector<EngramSource> src(2);
    for (uint32_t i = 0; i < 2; ++i) src[i] = {tables.layer_id(i), tmp, wo[i], so[i], tables.n_rows(i)};
    EngramHostConfig cfg;
    cfg.max_batch = 8;
    cfg.lru_bytes = size_t(64) << 20;
    cfg.io_fold_rows = {N, N};
    cfg.prefer_t0 = true;  // the raw M=1 route: begin()/rows() served by the single-submission T0 prefetcher
    EngramHost host;
    CHECK(host.open(tables_path, src, &err, cfg));
    if (!host.t0_active()) {
        std::printf("SKIP engram hit path: T0 prefetcher unavailable here (%s)\n", err.c_str());
        std::remove(tmp.c_str());
        return;
    }
    const size_t row = size_t(host.n_cols()) * host.head_dim();
    std::vector<float> first(2 * row), again(2 * row);
    std::string why;
    // Cold M=1 step: real reads.
    const std::vector<int32_t> toks{11, 12, 13, 14, 15, 16, 17, 18};
    for (uint32_t p = 0; p < toks.size(); ++p) {
        CHECK(host.begin(toks[p], p, &why));
        for (size_t s = 0; s < 2; ++s) CHECK(host.rows(s, first.data() + s * row, &why));
        host.end();
    }
    // Same sequence again (multi-turn / prefix replay): every row is now a host-LRU hit.
    host.reset_batch_stats();
    CHECK(host.seed_history(toks.data(), 0, &why));
    for (uint32_t p = 0; p < toks.size(); ++p) {
        CHECK(host.begin(toks[p], p, &why));
        // Ready at submit time: the engine folds Engram into ONE unified submission (no per-layer split / drain).
        CHECK(host.step_ready());
        for (size_t s = 0; s < 2; ++s) CHECK(host.rows(s, again.data() + s * row, &why));
        host.end();
    }
    EngramBatchStats st = host.batch_stats();
    CHECK(st.steps == toks.size() && st.no_io_batches == toks.size());
    CHECK(st.submits == 0u && st.windows == 0u && st.lru_hits == st.unique_rows);  // zero syscalls, zero windows
    CHECK(std::memcmp(first.data(), again.data(), first.size() * 4) == 0);         // the last step's rows: identical
    // Batched verify (M=2..6): an all-hit batch is ready at submit -> verify_engram_cuts() returns no cut, so the
    // ZERO_HOST verify takes the single submission (no staged split, no two extra queue drains).
    for (uint32_t M = 2; M <= 6; ++M) {
        std::vector<uint32_t> ids(toks.begin(), toks.begin() + M);
        CHECK(host.seed_history(toks.data(), 1, &why));
        CHECK(host.prefetch_batch(ids.data(), M, 1, &why));
        host.end();
        CHECK(host.prefetch_batch(ids.data(), M, 1, &why));  // second pass: all hits
        const bool ready = host.batch_ready();
        CHECK(ready);
        const std::vector<std::vector<uint32_t>> cuts{{10u, 20u}, {10u, 20u}, {10u, 20u}};
        // Smart split: all-hit/ready stays 1-submit (ONE_SUBMIT zero-sync fast path); a cold miss (ready=false)
        // switches to the staged overlap even with ONE_SUBMIT=1, while EN_HIT_UNIFIED=0 forces staged.
        const bool ready_unified = verify_engram_ready_unified(ready, true);
        CHECK(ready_unified && verify_engram_cuts(ready_unified, 2, 100, cuts).empty());
        CHECK(!verify_engram_ready_unified(false, true));
        CHECK(!verify_engram_cuts(verify_engram_ready_unified(false, true), 2, 100, cuts).empty());
        CHECK(!verify_engram_ready_unified(true, false));
        CHECK(!verify_engram_cuts(verify_engram_ready_unified(true, false), 2, 100, cuts).empty());
        // Bit-exact area Engram row bytes on the all-hit path (raw [M][n_cols][264] assembly).
        {
            const size_t ncols = host.n_cols(), rb = host.row_bytes();
            std::vector<uint8_t> raw(size_t(M) * 2u * ncols * rb, 0xa5);
            for (size_t slot = 0; slot < 2; ++slot)
                for (uint32_t m = 0; m < M; ++m)
                    CHECK(host.rows_batch_raw(slot, m,
                                              raw.data() + (slot * size_t(M) + m) * ncols * rb, &why));
            vj::HashPlanner hp;
            CHECK(hp.init(tables, 4096, &err));
            hp.seed(reinterpret_cast<const uint32_t*>(toks.data()), 1, 0, nullptr);
            std::vector<uint32_t> planned(size_t(M) * 2u * ncols);
            hp.plan(ids.data(), M, 1, nullptr, planned.data());
            for (uint32_t m = 0; m < M; ++m)
                for (size_t slot = 0; slot < 2; ++slot)
                    for (size_t c = 0; c < ncols; ++c) {
                        const uint32_t real_row = planned[(size_t(m) * 2u + slot) * ncols + c];
                        const uint64_t io_row = real_row % N;
                        const uint8_t* got = raw.data() + (slot * size_t(M) + m) * ncols * rb + c * rb;
                        for (uint32_t b = 0; b < 256; ++b)
                            CHECK(got[b] == pat(wo[slot] + io_row * 256 + b));
                        for (uint32_t b = 0; b < 8; ++b)
                            CHECK(got[256 + b] == pat(so[slot] + io_row * 8 + b));
                    }
        }
        host.end();
    }
    std::printf("engram hit path: %zu M=1 steps all-LRU (0 submits, 0 windows), step_ready() at submit; verify "
                "M=2..6 all-hit batches ready -> single submission, bit-exact raw rows\n", toks.size());
    std::remove(tmp.c_str());
}
}  // namespace engramtest

// =====================================================================================================================
// (c) AQL template cache: DSpark reuse=1 + multi-width verify, real kfd::Device on in-memory rings
// =====================================================================================================================
namespace vegajet::kfd {
struct CachingTrifectaCpuTest {
    static constexpr size_t kNr = 3, kRing = 2048, kArgBytes = 64;
    struct Rig {
        Device dev;
        std::array<std::vector<AqlDispatchPacket>, kNr> rings;
        std::array<std::vector<uint8_t>, kNr> pools;
        std::array<uint64_t, kNr> rd{}, wr{}, db{};
        std::array<AmdSignal, kNr> sig{};
        uint32_t slots = 0;
    };
    static void init(Rig& g, uint32_t pool_slots) {
        g.slots = pool_slots;
        g.dev.queues_.resize(kNr);
        g.dev.active_compute_ranks_ = kNr;
        for (size_t t = 0; t < kNr; ++t) {
            auto& q = g.dev.queues_[t];
            g.rings[t].assign(kRing, AqlDispatchPacket{});
            g.pools[t].assign(size_t(pool_slots) * 1024u, 0u);
            q.queue_active = true;
            q.ring_packets = kRing;
            q.ring_buf.host_ptr = g.rings[t].data();
            q.read_ptr = &g.rd[t];
            q.write_ptr = &g.wr[t];
            q.doorbell = &g.db[t];
            q.completion_sig = &g.sig[t];
            q.kernarg_host = g.pools[t].data();
            q.kernarg_va = 0x100000000ull;
            q.rw_ptr_buf.va = 0x200000000ull;
            q.kernarg_slots_total = pool_slots;
            q.kernarg_keys.assign(pool_slots, KfdAqlQueue::KernargSlotKey{});
            q.ring_guard.retune(kRing);
        }
    }
    static void complete(Rig& g, size_t t) {  // CP consumed everything + completion barrier retired
        g.rd[t] = g.wr[t];
        g.sig[t].value = 0;
        auto& q = g.dev.queues_[t];
        q.staged_packets = 0;
        if (q.kernarg_fence_end == q.next_write_idx) q.kernarg_slot = 0;
    }

    struct Template {
        std::vector<LoadedKernel> kernels;
        std::vector<std::array<uint8_t, kArgBytes>> args;
        std::vector<AqlPrebakedDispatch> specs;
    };
    static void make(Template& tp, size_t n, uint64_t kbase, bool collectives) {
        tp.kernels.assign(n, LoadedKernel{});
        tp.args.assign(n, {});
        tp.specs.assign(n, AqlPrebakedDispatch{});
        for (size_t i = 0; i < n; ++i) {
            tp.kernels[i].kd_gpu_va = kbase + i * 0x100ull;
            tp.kernels[i].kernarg_size = 256;
            for (size_t j = 0; j < kArgBytes; ++j) tp.args[i][j] = uint8_t(0x20 + ((i * 13 + j) & 0x3f));
            auto& sp = tp.specs[i];
            sp.kernel = &tp.kernels[i];
            sp.grid_x = 256;
            sp.block_x = 256;
            sp.kernarg_bytes = kArgBytes;
            sp.kernargs = tp.args[i].data();
            sp.barrier = 1;
            sp.system_collective = collectives && i % 40 == 7 ? 1u : 0u;
        }
    }
    static void set_pos(Template& tp, uint32_t pos) {
        for (auto& a : tp.args) std::memcpy(a.data(), &pos, 4);
    }
    // Kernarg bytes of the packets just written to rank t's ring (last `n` dispatch packets before the barrier).
    static std::vector<uint8_t> slot_bytes(const Rig& g, size_t t, uint64_t first_idx, size_t n) {
        std::vector<uint8_t> out(n * 1024u);
        const auto& q = g.dev.queues_[t];
        for (size_t i = 0; i < n; ++i) {
            const auto& pkt = g.rings[t][(first_idx + i) % kRing];
            const uint64_t off = pkt.kernarg_address - q.kernarg_va;
            CHECK(off % 1024u == 0u && off / 1024u < g.slots);
            std::memcpy(out.data() + i * 1024u, static_cast<const uint8_t*>(q.kernarg_host) + off, 1024u);
        }
        return out;
    }

    // Verify widths M=2..6: rank 0 carries 1983 packets at M=6 (the measured task-1506 shape), ranks 1-2 half.
    static size_t verify_packets(uint32_t M, size_t t) {
        const size_t r0 = M == 6 ? 1983u : M == 5 ? 1650u : M == 4 ? 1320u : M == 3 ? 990u : 660u;
        return t == 0 ? r0 : (r0 + 1) / 2;
    }

    struct Counters {
        uint64_t dspark = 0, dspark_reuse = 0, verify = 0, verify_reuse = 0, token = 0, token_reuse = 0;
        double verify_warm_us = 0, verify_cold_us = 0;
        uint64_t warm_n = 0, cold_n = 0;
    };

    // One decode cycle per step: M=1 token prebaked (legacy ring), DSpark proposal (55 packets, staged + group
    // publish), then a verify of width M (K varying 6 -> 3 -> 2 -> 4 -> 5 ...).
    static void cycle(Rig& g, std::array<Template, kNr>& token, std::array<Template, kNr>& prop,
                      std::map<uint32_t, std::array<Template, kNr>>& ver, uint32_t M, uint32_t pos, bool template_mode,
                      Counters& c, bool check_bits) {
        for (size_t t = 0; t < kNr; ++t) {
            set_pos(token[t], pos);
            bool reused = false;
            std::string why;
            const auto tst = g.dev.submit_prebaked(t, token[t].specs, &why, true, &reused);
            if (tst != PrebakedStatus::Submitted) std::printf("token submit: %s\n", why.c_str());
            CHECK(tst == PrebakedStatus::Submitted);
            ++c.token;
            c.token_reuse += reused;
            complete(g, t);
        }
        for (size_t t = 0; t < kNr; ++t) {
            set_pos(prop[t], pos);
            bool reused = false;
            std::string why;
            PrebakedStatus st = PrebakedStatus::Fallback;
            if (template_mode) st = g.dev.submit_proposal_prebaked(t, prop[t].specs, &why, false, &reused, 0xD5A7u);
            // Legacy route (what try_prebaked did before): the shared q.prebaked at the moving kernarg_slot base.
            if (st == PrebakedStatus::Fallback)
                st = g.dev.submit_prebaked(t, prop[t].specs, &why, false, &reused, true, true);
            CHECK(st == PrebakedStatus::Submitted);
            ++c.dspark;
            c.dspark_reuse += reused;
        }
        for (size_t t = 0; t < kNr; ++t) {
            CHECK(g.dev.publish_prebaked(t));
            complete(g, t);
        }
        auto& vt = ver[M];
        for (size_t t = 0; t < kNr; ++t) {
            set_pos(vt[t], pos);
            bool reused = false;
            std::string why;
            const uint64_t first = g.wr[t];
            const auto t0 = std::chrono::steady_clock::now();
            CHECK(g.dev.submit_verify_prebaked(t, vt[t].specs, &why, &reused, 0x7E000ull + M) == PrebakedStatus::Submitted);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            (reused ? c.verify_warm_us : c.verify_cold_us) += us;
            (reused ? c.warm_n : c.cold_n) += 1;
            ++c.verify;
            c.verify_reuse += reused;
            if (check_bits && reused && t == 0) {
                // Bit-exact kernargs: the patched template equals a fresh bake of the same launches.
                Rig& fresh = fresh_rig(g.slots);
                fresh.dev.queues_[0].verify_prebaked_chunks.clear();
                bool r2 = true;
                std::string w2;
                const uint64_t f0 = fresh.wr[0];
                CHECK(fresh.dev.submit_verify_prebaked(0, vt[0].specs, &w2, &r2, 1) == PrebakedStatus::Submitted && !r2);
                CHECK(slot_bytes(g, 0, first, vt[0].specs.size()) == slot_bytes(fresh, 0, f0, vt[0].specs.size()));
                complete(fresh, 0);
            }
            complete(g, t);
        }
    }

    // A kfd::Device torn down with these in-memory queues reports "device memory left to process teardown" and
    // quarantines the whole process, so every rig lives until exit (intentionally never destroyed).
    static Rig& fresh_rig(uint32_t slots) {
        static Rig* r = nullptr;
        if (!r) {
            r = new Rig();
            init(*r, slots);
        }
        return *r;
    }
    static Counters run_mode(bool template_mode, bool check_bits) {
        Rig& g = *new Rig();
        init(g, template_mode ? 2048u + 14336u : 2048u);
        std::array<Template, kNr> token, prop;
        std::map<uint32_t, std::array<Template, kNr>> ver;
        for (size_t t = 0; t < kNr; ++t) {
            make(token[t], 399, 0x300000000ull, true);
            make(prop[t], 55, 0x400000000ull, true);
            for (uint32_t M = 2; M <= 6; ++M) make(ver[M][t], verify_packets(M, t), 0x500000000ull + (uint64_t(M) << 24), true);
        }
        Counters c;
        const uint32_t widths[] = {6, 3, 2, 4, 5, 6, 3, 2, 6, 6, 2, 3, 5, 4, 6, 2, 3, 4, 5, 6};
        uint32_t pos = 1000;
        for (int round = 0; round < 3; ++round)
            for (uint32_t M : widths) cycle(g, token, prop, ver, M, pos++, template_mode, c, check_bits && round == 1);
        if (template_mode) {
            // Every width + the proposal are resident simultaneously in the template region of every rank.
            for (size_t t = 0; t < kNr; ++t) {
                CHECK(g.dev.cached_prebaked_entries(t, 1) == 5u);
                CHECK(g.dev.cached_prebaked_entries(t, 2) == 1u);
                for (const auto& e : g.dev.queues_[t].verify_prebaked_chunks)
                    CHECK(e.state.base_slot >= 2048u && e.state.base_slot + e.state.spec.size() <= g.slots);
            }
        }
        return c;
    }

    static void run() {
        const Counters legacy = run_mode(false, false);
        const Counters tmpl = run_mode(true, true);
        const uint64_t cycles = 3 * 20;
        // task-1495 baseline reproduced: the proposal re-bakes on every step (shared q.prebaked, moving base).
        CHECK(legacy.dspark == cycles * kNr && legacy.dspark_reuse == 0u);
        // task-1506 baseline: every width switch evicts (M=6 uses 1983 of 2048 slots) -> mostly cold builds.
        CHECK(legacy.verify_reuse < legacy.verify / 2);
        // Fixed: DSpark reuse=1 on every step after the first; verify only builds each width once per rank.
        CHECK(tmpl.dspark_reuse == tmpl.dspark - kNr);
        CHECK(tmpl.verify - tmpl.verify_reuse == 5u * kNr);
        // The M=1 token template no longer shares q.prebaked with the proposal: it re-bakes only once per rank
        // (legacy: re-baked after every proposal).
        CHECK(tmpl.token_reuse == tmpl.token - kNr && legacy.token_reuse < tmpl.token_reuse);
        const double warm = tmpl.warm_n ? tmpl.verify_warm_us / double(tmpl.warm_n) : 0.0;
        const double cold = tmpl.cold_n ? tmpl.verify_cold_us / double(tmpl.cold_n) : 0.0;
        std::printf("aql template cache: legacy dspark reuse %llu/%llu, verify reuse %llu/%llu | template region dspark "
                    "reuse %llu/%llu, verify reuse %llu/%llu (5 cold builds/rank), M=1 token reuse legacy %llu/%llu -> "
                    "%llu/%llu, verify AQL replay warm %.1f us vs cold bake %.1f us per rank\n",
                    static_cast<unsigned long long>(legacy.dspark_reuse), static_cast<unsigned long long>(legacy.dspark),
                    static_cast<unsigned long long>(legacy.verify_reuse), static_cast<unsigned long long>(legacy.verify),
                    static_cast<unsigned long long>(tmpl.dspark_reuse), static_cast<unsigned long long>(tmpl.dspark),
                    static_cast<unsigned long long>(tmpl.verify_reuse), static_cast<unsigned long long>(tmpl.verify),
                    static_cast<unsigned long long>(legacy.token_reuse), static_cast<unsigned long long>(legacy.token),
                    static_cast<unsigned long long>(tmpl.token_reuse), static_cast<unsigned long long>(tmpl.token),
                    warm, cold);
    }
};
}  // namespace vegajet::kfd

namespace templcache {
struct E {
    uint32_t M;
    int id;
};
void bucketed() {
    using namespace vegajet::ds41cache;
    std::list<E> l;
    auto bucket = [](const E& e) { return e.M; };
    for (int i = 0; i < 64; ++i) insert_bucketed(l, E{6, i}, true, bucket);
    for (int i = 0; i < 500; ++i) insert_bucketed(l, E{uint32_t(2 + i % 4), 1000 + i}, true, bucket);  // M=2..5 churn
    CHECK(bucket_size(l, 6, bucket) == 64u);  // M=6 never evicted by other widths
    for (uint32_t M = 2; M <= 5; ++M) CHECK(bucket_size(l, M, bucket) == kPerWidthEntries);
    // Same-width churn evicts that width's own LRU entry.
    for (int i = 0; i < 10; ++i) insert_bucketed(l, E{6, 5000 + i}, true, bucket);
    CHECK(bucket_size(l, 6, bucket) == 64u);
    CHECK(std::none_of(l.begin(), l.end(), [](const E& e) { return e.M == 6 && e.id < 10; }));
    // Legacy FIFO budget untouched.
    std::list<E> legacy;
    for (int i = 0; i < 30; ++i) insert_bucketed(legacy, E{uint32_t(2 + i % 5), i}, false, bucket);
    CHECK(legacy.size() == 12u);
}
}  // namespace templcache

// =====================================================================================================================
// (a2) W83 live 40L regression: TURN_A_COLD -> TURN_B_PARTIAL_HIT -> TURN_A_FULL_HIT on the EXACT live geometry
// =====================================================================================================================
// The live 40L Recipe-D log printed `regions=54 (win=43 cmp=4 ikey=4 pool=3) compressed=2000 B/tok fixed=2930688 B
// chunk_rows=256000 B anchor=2930688 B`. This emulator rebuilds that table region for region in the engine's kv_record
// order (pool, win, ikey, cmp per source layer; the 3 DSpark draft rings L40..42 last) at --ctx 2048 and runs it on a
// TP=3 device: three independent per-rank copies of every region, StateIO::read from rank 0, StateIO::write broadcast
// to all ranks (VmEngine::prefix_cache_io). The target row of every rank reads only its own copy, the next token is the
// argmax of the AllReduced (all-rank) hidden, so any per-rank difference changes the output exactly like it would on
// the rig. Every circular write (43 rings incl. the DSpark draft rings, the 3 ratio-2 pools) is undone ds41_undo-style
// on a rejected verify row, the Engram n-gram history is host-global, and the DSpark committed window is re-seeded
// from kAnchorDsparkSeeded. Checked against an uncached device for every turn, then again from NVMe after a restart.
// Fault injection proves the harness catches each suspect class of the live bug (sharded state under a single-copy
// restore, a lost upload on one rank, an unseeded Engram history); the single-copy guard (StateIO::read_rank) and the
// restore read-back (StateIO::verify_restore) turn the first two from silent corruption into a safe fallback.
namespace liveaba {
using namespace vegajet::prefix12g;
using prefixemu::DsparkWindow;
using prefixemu::digest;
using prefixemu::put_row;

constexpr uint32_t kCtx = 2048, kTp = 3, kV = 3, kSlot = 528, kPoolHalf = 2u * 512u * 4u;  // one pool slot: value+gate
constexpr uint32_t kBackbone = 40, kDraft0 = 40, kDraftLayers = 3;

struct Geo {
    Layout L;
    std::vector<int> win;                 // layer -> region index (0..42)
    std::vector<int> pool, cmp, ikey;     // source layer -> region index (-1 = none)
    std::vector<uint32_t> ratio;          // source layer -> ratio (0 = not a source)
};

Geo live_geometry() {
    Geo g;
    g.win.assign(kBackbone + kDraftLayers, -1);
    g.pool.assign(kBackbone, -1);
    g.cmp.assign(kBackbone, -1);
    g.ikey.assign(kBackbone, -1);
    g.ratio.assign(kBackbone, 0);
    auto add = [&](RegionKind k, uint32_t layer, uint32_t ratio, uint32_t stride, uint32_t slots, uint64_t bytes) {
        RegionSpec r;
        r.kind = k; r.layer = layer; r.ratio = ratio; r.row_stride = stride; r.win_slots = slots; r.bytes = bytes;
        g.L.regions.push_back(r);
        return int(g.L.regions.size() - 1);
    };
    for (uint32_t l = 0; l < kBackbone; ++l) {
        const bool src = l == 2 || l == 8 || l == 14 || l == 20;
        const uint32_t ratio = l == 20 ? 1u : 2u;
        if (src && ratio > 1) g.pool[l] = add(RegionKind::Pool, l, ratio, 0, 0, uint64_t(ratio) * kPoolHalf);
        g.win[l] = add(RegionKind::Window, l, 1, kSlot, 128, 128ull * kSlot);
        if (src) {
            g.ratio[l] = ratio;
            g.ikey[l] = add(RegionKind::Ikey, l, ratio, 512, 0, uint64_t(kCtx / ratio) * 512u);
            g.cmp[l] = add(RegionKind::Cmp, l, ratio, 288, 0, uint64_t(kCtx / ratio) * 288u);
        }
    }
    for (uint32_t d = 0; d < kDraftLayers; ++d) g.win[kDraft0 + d] = add(RegionKind::Window, kDraft0 + d, 1, kSlot, 128, 128ull * kSlot);
    return g;
}

// Fault switches (all off = the production contract).
struct Faults {
    int sharded_region = -1;   // this region holds rank-specific bytes (a TP-sharded buffer mistaken for replicated)
    int lost_upload_rank = -1;  // restore writes never land on this rank for region `lost_upload_region`
    int lost_upload_region = -1;
};

struct TpDevice {
    const Geo& g;
    std::array<std::vector<std::vector<uint8_t>>, kTp> rank;
    Faults faults;
    explicit TpDevice(const Geo& geo) : g(geo) {
        for (auto& rk : rank)
            for (const auto& r : g.L.regions) rk.emplace_back(size_t(r.bytes), uint8_t(0));
    }
    void reset() {
        for (auto& rk : rank)
            for (auto& r : rk) std::fill(r.begin(), r.end(), uint8_t(0));
    }
    // VmEngine::prefix_cache_io: read rank 0, write every rank (upload_many_same); read_rank / verify_restore only
    // when the single-copy guard is armed.
    StateIO io(bool guard) {
        StateIO s;
        s.read = [this](size_t ri, uint64_t off, uint8_t* dst, size_t n, std::string* why) {
            if (ri >= rank[0].size() || off + n > rank[0][ri].size()) { if (why) *why = "oob read"; return false; }
            std::memcpy(dst, rank[0][ri].data() + off, n);
            return true;
        };
        s.write = [this](size_t ri, uint64_t off, const uint8_t* src, size_t n, std::string* why) {
            for (uint32_t t = 0; t < kTp; ++t) {
                if (ri >= rank[t].size() || off + n > rank[t][ri].size()) { if (why) *why = "oob write"; return false; }
                if (int(t) == faults.lost_upload_rank && int(ri) == faults.lost_upload_region) continue;
                std::memcpy(rank[t][ri].data() + off, src, n);
            }
            return true;
        };
        if (guard) {
            s.ranks = kTp;
            s.verify_restore = true;
            s.read_rank = [this](uint32_t t, size_t ri, uint64_t off, uint8_t* dst, size_t n, std::string* why) {
                if (t >= kTp || ri >= rank[t].size() || off + n > rank[t][ri].size()) { if (why) *why = "oob"; return false; }
                std::memcpy(dst, rank[t][ri].data() + off, n);
                return true;
            };
        }
        return s;
    }
};

struct Host {
    std::vector<int32_t> ngram_hist = std::vector<int32_t>(kCtx, 0);  // process-global, position-addressed
};

// Sampled attention read: two words of every ring slot (the window [p-127, p] covers every slot once p >= 127).
uint64_t ring_read(const std::vector<uint8_t>& ring, uint64_t h) {
    for (uint32_t s = 0; s < 128; ++s) {
        uint64_t a = 0, b = 0;
        std::memcpy(&a, ring.data() + size_t(s) * kSlot, 8);
        std::memcpy(&b, ring.data() + size_t(s) * kSlot + kSlot - 8, 8);
        h = mix(h ^ a ^ (b << 1) ^ s);
    }
    return h;
}
// Completed compressed rows [0, n): first and last word of every row (rows >= n are masked: never read).
uint64_t rows_read(const std::vector<uint8_t>& reg, uint32_t n, uint32_t stride, uint64_t h) {
    for (uint32_t r = 0; r < n; ++r) {
        uint64_t a = 0, b = 0;
        std::memcpy(&a, reg.data() + size_t(r) * stride, 8);
        std::memcpy(&b, reg.data() + size_t(r) * stride + stride - 8, 8);
        h = mix(h ^ a ^ (b << 3));
    }
    return h;
}

// One target row at position p on every rank. Ranks run the same replicated math on their own copy; the per-rank
// hidden is AllReduced (rank-ordered combine) and its argmax is the next token on every rank.
struct RowOut { int32_t next; };
RowOut target_row(TpDevice& d, Host& host, int32_t tok, uint32_t p, bool write_draft_ring) {
    const Geo& g = d.g;
    host.ngram_hist[p] = tok;
    const int32_t a = p >= 1 ? host.ngram_hist[p - 1] : -7, b = p >= 2 ? host.ngram_hist[p - 2] : -9;
    const uint64_t engram = mix(uint64_t(uint32_t(tok)) * 31u ^ uint64_t(uint32_t(a)) * 1009u ^ uint64_t(uint32_t(b)) * 7919u);
    std::array<uint64_t, kTp> hid{};
    for (uint32_t t = 0; t < kTp; ++t) {
        auto& R = d.rank[t];
        uint64_t h = mix(engram ^ (uint64_t(p) << 32));
        for (uint32_t l = 0; l < kBackbone; ++l) {
            const int wi = g.win[l];
            const uint64_t shard = (wi == d.faults.sharded_region) ? uint64_t(t + 1) * 0x9E3779B97F4A7C15ull : 0ull;
            put_row(R[wi], size_t(p % 128) * kSlot, kSlot, h ^ (uint64_t(l) << 48) ^ shard);
            h = ring_read(R[wi], h);
            if (g.ratio[l]) {
                const uint32_t r = g.ratio[l];
                h = rows_read(R[g.cmp[l]], p / r, 288, h);  // groups completed before p (rows >= p / r are masked)
                h = rows_read(R[g.ikey[l]], p / r, 512, h);
                uint64_t lat = h ^ 0x44;
                if (r > 1) {
                    const int pi = g.pool[l];
                    const uint64_t pshard = (pi == d.faults.sharded_region) ? uint64_t(t + 7) << 40 : 0ull;
                    put_row(R[pi], size_t(p % r) * kPoolHalf, kPoolHalf, h ^ 0x44 ^ pshard);
                    if (p % r == r - 1) lat = digest(R[pi], 0, size_t(r) * kPoolHalf, 0x55);
                }
                if ((p + 1) % r == 0) {  // group complete: row p / r
                    const uint64_t cs = (g.cmp[l] == d.faults.sharded_region) ? uint64_t(t + 3) << 44 : 0ull;
                    put_row(R[g.cmp[l]], size_t(p / r) * 288, 288, lat ^ 0x66 ^ cs);
                    put_row(R[g.ikey[l]], size_t(p / r) * 512, 512, lat ^ 0x77);
                }
            }
        }
        if (write_draft_ring)  // DSpark verify_seed: main_x -> draft KV of this position on every draft stage ring
            for (uint32_t s = 0; s < kDraftLayers; ++s) put_row(R[g.win[kDraft0 + s]], size_t(p % 128) * kSlot, kSlot, h ^ (0x99ull + s));
        hid[t] = h;
    }
    uint64_t ar = 0x1234;
    for (uint32_t t = 0; t < kTp; ++t) ar = mix(ar ^ hid[t]);  // rank-ordered AllReduce: identical ranks -> identical
    return {int32_t(ar % kV)};
}

std::vector<int32_t> dspark_propose(const TpDevice& d, const DsparkWindow& w, uint32_t K) {
    uint64_t h = mix(uint64_t(uint32_t(w.consumed)) ^ (uint64_t(w.end) << 20));
    for (uint32_t s = 0; s < kDraftLayers; ++s) h = ring_read(d.rank[0][d.g.win[kDraft0 + s]], h);
    std::vector<int32_t> out(K);
    int32_t prev = w.predicted;
    for (uint32_t j = 0; j < K; ++j) {
        h = mix(h ^ uint64_t(uint32_t(prev)) ^ (uint64_t(j) << 40));
        out[j] = int32_t((h >> 17) % kV);
        prev = out[j];
    }
    return out;
}

struct Trace {
    std::vector<int32_t> tokens;
    std::vector<std::vector<int32_t>> proposals;
    std::vector<uint32_t> accepts, verify_pos;
    uint32_t rollbacks = 0;
    bool first_verify_rolled_back = false;
    bool operator==(const Trace& o) const {
        return tokens == o.tokens && proposals == o.proposals && accepts == o.accepts && verify_pos == o.verify_pos &&
               rollbacks == o.rollbacks;
    }
};

struct Session {
    TpDevice& dev;
    Host& host;
    PrefixCache* cache = nullptr;
    bool guard = true;              // single-copy guard + restore read-back (the fix)
    bool seed_engram = true;        // EngramHost::seed_history on restore
    uint32_t K = 3;
    DsparkWindow win{};
    RestorePlan last_plan{};
    uint32_t prefix_start = 0;
    bool restore_failed = false;

    uint32_t anchor_flags(uint32_t pos) const { return (pos > 0 && win.end == pos) ? kAnchorDsparkSeeded : 0u; }
    int32_t step(int32_t tok, uint32_t pos, bool need_logits) {
        const bool contiguous = pos == 0 || win.end == pos;
        win = {};
        const RowOut o = target_row(dev, host, tok, pos, true);
        if (contiguous) win = {pos + 1, tok, need_logits ? o.next : -1};
        return o.next;
    }
    int32_t prefill(const std::vector<int32_t>& prompt, uint32_t* pos) {
        prefix_start = 0;
        last_plan = {};
        restore_failed = false;
        bool restored = false;
        if (cache) {
            StateIO io = dev.io(guard);
            RestorePlan plan;
            std::string why;
            const bool ok = cache->restore(prompt.data(), uint32_t(prompt.size()), io,
                                           [&](std::string*) { dev.reset(); win = {}; return true; }, &plan, &why);
            restore_failed = !ok;
            if (ok && plan.anchor_tokens > 0) {
                const ResumePoint rp = resume_after_restore(plan, prompt.data(), uint32_t(prompt.size()), true);
                prefix_start = rp.prefix_start;
                if (rp.seed_dspark) win = {rp.dspark_end, rp.dspark_consumed, -1};
                if (seed_engram)
                    for (uint32_t i = 0; i < prefix_start; ++i) host.ngram_hist[i] = prompt[i];
                last_plan = plan;
                restored = true;
            }
        }
        if (!restored) {  // miss, or a failed restore: reset_sequence and prefill from 0 (always correct)
            dev.reset();
            win = {};
        }
        *pos = prefix_start;
        int32_t next = -1;
        for (size_t i = prefix_start; i < prompt.size(); ++i) {
            next = step(prompt[i], (*pos)++, i + 1 == prompt.size());
            if (cache && *pos % kChunkTokens == 0) {
                StateIO io = dev.io(guard);
                std::string why;
                cache->save_chunk(prompt.data(), uint32_t(prompt.size()), *pos - kChunkTokens, io, true, &why,
                                  anchor_flags(*pos));
            }
        }
        return next;
    }
    Trace generate(const std::vector<int32_t>& prompt, uint32_t max_tokens) {
        Trace t;
        uint32_t pos = 0;
        int32_t next = prefill(prompt, &pos);
        const Geo& g = dev.g;
        while (t.tokens.size() < max_tokens) {
            t.tokens.push_back(next);
            if (t.tokens.size() >= max_tokens) break;
            if (win.ready(pos)) {
                const std::vector<int32_t> draft = dspark_propose(dev, win, K);
                t.proposals.push_back(draft);
                const uint32_t M = 1 + K, pos0 = pos;
                // ds41_undo: snapshot every circular slot a verify row overwrites (43 rings + 3 pools) on every rank
                std::vector<std::array<std::vector<uint8_t>, kTp>> undo(M);
                const DsparkWindow prior = win;
                win = {};
                std::vector<int32_t> rows{next};
                rows.insert(rows.end(), draft.begin(), draft.end());
                std::vector<int32_t> outs(M);
                auto circ = [&](uint32_t p, auto&& fn) {
                    for (uint32_t l = 0; l < kBackbone + kDraftLayers; ++l) fn(g.win[l], size_t(p % 128) * kSlot, size_t(kSlot));
                    for (uint32_t l = 0; l < kBackbone; ++l)
                        if (g.pool[l] >= 0) fn(g.pool[l], size_t(p % g.ratio[l]) * kPoolHalf, size_t(kPoolHalf));
                };
                for (uint32_t j = 0; j < M; ++j) {
                    for (uint32_t r = 0; r < kTp; ++r) {
                        auto& u = undo[j][r];
                        u.clear();
                        circ(pos0 + j, [&](int ri, size_t off, size_t n) {
                            const auto& src = dev.rank[r][ri];
                            u.insert(u.end(), src.begin() + off, src.begin() + off + n);
                        });
                    }
                    outs[j] = target_row(dev, host, rows[j], pos0 + j, true).next;
                }
                uint32_t acc = 0;
                while (acc < K && draft[acc] == outs[acc]) ++acc;
                for (uint32_t j = M; j-- > acc + 1;)  // newest first: aliased pool slots of rows j and j+2
                    for (uint32_t r = 0; r < kTp; ++r) {
                        size_t at = 0;
                        circ(pos0 + j, [&](int ri, size_t off, size_t n) {
                            std::memcpy(dev.rank[r][ri].data() + off, undo[j][r].data() + at, n);
                            at += n;
                        });
                    }
                if (acc < K) {
                    if (t.verify_pos.empty()) t.first_verify_rolled_back = true;
                    ++t.rollbacks;
                }
                win = prior.end == pos0 ? DsparkWindow{pos0 + acc + 1, acc ? draft[acc - 1] : next, outs[acc]} : DsparkWindow{};
                t.accepts.push_back(acc);
                t.verify_pos.push_back(pos0);
                pos += 1 + acc;
                for (uint32_t j = 0; j < acc && t.tokens.size() < max_tokens; ++j) t.tokens.push_back(draft[j]);
                next = outs[acc];
            } else {
                next = step(next, pos++, true);
            }
        }
        return t;
    }
};

std::vector<int32_t> toks(uint32_t n, uint64_t seed) {
    std::vector<int32_t> v(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = int32_t(mix(seed + i) % 4096u);  // prompt ids (any vocabulary)
    return v;
}

// Committed state [0, P) of every rank equals the reference device's rank-0 state (replicated contract).
bool committed_equal(const TpDevice& a, const TpDevice& ref, uint32_t P) {
    const Geo& g = a.g;
    for (uint32_t t = 0; t < kTp; ++t)
        for (size_t ri = 0; ri < g.L.regions.size(); ++ri) {
            const RegionSpec& r = g.L.regions[ri];
            size_t n = a.rank[t][ri].size();
            if (r.kind == RegionKind::Cmp || r.kind == RegionKind::Ikey) n = size_t(P / r.ratio) * r.row_stride;
            if (r.kind == RegionKind::Pool) continue;  // slots of positions >= P may hold undone-then-rewritten bytes
            if (std::memcmp(a.rank[t][ri].data(), ref.rank[0][ri].data(), n) != 0) return false;
        }
    return true;
}

uint64_t vm_swap_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("VmSwap:", 0) == 0) return std::strtoull(line.c_str() + 7, nullptr, 10);
    return 0;
}

PersistOptions persist(bool load) {
    PersistOptions po;
    po.namespace_tag = "w83-live-aba";
    po.disk_cap_bytes = 1ull << 30;
    po.disk_free_reserve_bytes = 0;
    po.load_existing = load;
    po.async_writer = true;
    return po;
}

struct Turns {
    std::vector<int32_t> a, b;
};
Turns live_turns() {
    // ~400-token chat prompts sharing a 395-token system/context prefix (3 full chunks = 384 cached tokens), like the
    // live socket run (turn A: question 1, turn B: question 2).
    const auto shared = toks(395, 0x5EED);
    Turns t{shared, shared};
    const auto qa = toks(12, 0xA001), qb = toks(15, 0xB002);
    t.a.insert(t.a.end(), qa.begin(), qa.end());
    t.b.insert(t.b.end(), qb.begin(), qb.end());
    return t;
}

// The live sequence on one process + its uncached references. Returns false when TURN_A_FULL_HIT != TURN_A_COLD.
struct AbaResult {
    Trace cold_a, partial_b, full_a, ref_a, ref_b;
    RestorePlan plan_b, plan_a;
    Stats stats;
};
AbaResult run_aba(const Geo& g, const Faults& f, bool guard, bool seed_engram, const std::string& dir, bool load) {
    AbaResult out;
    const Turns T = live_turns();
    constexpr uint32_t kGen = 48;  // TURN_A_COLD (48 tok)
    {
        TpDevice rd(g);
        rd.faults.sharded_region = f.sharded_region;  // the reference runs the same (possibly sharded) model
        Host rh;
        Session r{rd, rh, nullptr};
        out.ref_a = r.generate(T.a, kGen);
        TpDevice rd2(g);
        rd2.faults.sharded_region = f.sharded_region;
        Host rh2;
        Session r2{rd2, rh2, nullptr};
        out.ref_b = r2.generate(T.b, kGen);
    }
    auto cache_owner = std::make_unique<PrefixCache>(g.L, kHardCapBytes, dir, persist(load));
    PrefixCache* cache = cache_owner.get();
    TpDevice dev(g);
    dev.faults = f;
    Host host;
    Session s{dev, host, cache, guard, seed_engram};
    out.cold_a = s.generate(T.a, kGen);
    out.partial_b = s.generate(T.b, kGen);
    out.plan_b = s.last_plan;
    out.full_a = s.generate(T.a, kGen);
    out.plan_a = s.last_plan;
    cache->flush();
    out.stats = cache->stats();
    return out;
}

void run(const std::filesystem::path& dir) {
    const Geo g = live_geometry();
    std::string err;
    CHECK(g.L.validate(&err));
    // 1. The cached layout is byte-for-byte the live one.
    const std::string sum = g.L.summary();
    CHECK(sum.find("regions=54 (win=43 cmp=4 ikey=4 pool=3) compressed=2000 B/tok fixed=2930688 B chunk_rows=256000 B "
                   "anchor=2930688 B") == 0);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    // 2. Production contract: A_COLD -> B_PARTIAL_HIT -> A_FULL_HIT, all bit-exact, written through to NVMe.
    const AbaResult R = run_aba(g, {}, /*guard=*/true, /*seed_engram=*/true, dir.string(), /*load=*/false);
    CHECK(R.cold_a == R.ref_a);
    CHECK(R.partial_b == R.ref_b);
    CHECK(R.full_a == R.cold_a);  // TURN_A_COLD == TURN_A_FULL_HIT
    CHECK(R.plan_b.matched_tokens == 384u && R.plan_b.anchor_tokens == 384u && R.plan_b.write_calls == 54u);
    CHECK(R.plan_a.matched_tokens == 384u && R.plan_a.anchor_tokens == 384u && R.plan_a.write_calls == 54u);
    CHECK((R.plan_a.anchor_flags & kAnchorDsparkSeeded) && (R.plan_b.anchor_flags & kAnchorDsparkSeeded));
    // MTP/DSpark rollback right after the cached restore: the first decode step is a verify that rejects drafts.
    CHECK(!R.full_a.verify_pos.empty() && R.full_a.verify_pos.front() == uint32_t(live_turns().a.size()));
    CHECK(R.full_a.rollbacks > 0u && R.full_a.rollbacks == R.cold_a.rollbacks);
    CHECK(R.stats.rank_mismatches == 0u && R.stats.restore_verify_failures == 0u);
    std::printf("live aba (54 regions, TP=3): A_COLD == A_FULL_HIT (%zu tok, %zu verifies, %u rollbacks, first verify at "
                "pos %u %s), B_PARTIAL_HIT == uncached, restored 384 tok in %u writes\n",
                R.full_a.tokens.size(), R.full_a.accepts.size(), R.full_a.rollbacks,
                R.full_a.verify_pos.empty() ? 0u : R.full_a.verify_pos.front(),
                R.full_a.first_verify_rolled_back ? "rejected drafts" : "accepted all", R.plan_a.write_calls);

    // 3. Restart: reload the checksummed NVMe records, serve A and B from them, still bit-exact.
    {
        PrefixCache cache(g.L, kHardCapBytes, dir.string(), persist(true));
        const Stats boot = cache.stats();
        CHECK(boot.loaded_records >= 3u && boot.checksum_failures == 0u);
        const Turns T = live_turns();
        TpDevice dev(g);
        Host host;
        Session s{dev, host, &cache};
        const Trace a = s.generate(T.a, 48);
        CHECK(s.last_plan.anchor_tokens == 384u && a == R.ref_a);
        const Trace b = s.generate(T.b, 48);
        CHECK(s.last_plan.anchor_tokens == 384u && b == R.ref_b);
        CHECK(cache.stats().spill_reads >= 1u);
        TpDevice rd(g);
        Host rh;
        Session ref{rd, rh, nullptr};
        (void)ref.generate(T.b, 48);
        CHECK(committed_equal(dev, rd, uint32_t(T.b.size())));
        std::printf("live aba restart: %llu records reloaded, A/B served from NVMe (%llu spill reads) bit-exact\n",
                    static_cast<unsigned long long>(boot.loaded_records),
                    static_cast<unsigned long long>(cache.stats().spill_reads));
    }
    std::filesystem::remove_all(dir, ec);

    // 4. Fault class: a TP-sharded region under the single-copy restore. Pre-fix (no guard) the broadcast of rank 0's
    //    bytes corrupts ranks 1/2 and TURN_A_FULL_HIT diverges from TURN_A_COLD; with the guard the capture is refused
    //    (nothing cached) and every turn stays exact.
    for (int victim : {g.win[37], g.pool[8], g.cmp[14]}) {
        Faults f;
        f.sharded_region = victim;
        const AbaResult bad = run_aba(g, f, /*guard=*/false, true, "", false);
        CHECK(bad.cold_a == bad.ref_a);   // the uncached path is self-consistent
        CHECK(!(bad.full_a == bad.cold_a));  // bug reproduced: single-copy restore of rank-specific bytes
        const AbaResult fixed = run_aba(g, f, /*guard=*/true, true, "", false);
        CHECK(fixed.full_a == fixed.cold_a && fixed.partial_b == fixed.ref_b);
        CHECK(fixed.stats.rank_mismatches >= 1u && fixed.plan_a.anchor_tokens == 0u);
        std::printf("live aba fault sharded %s L%u: unguarded A_FULL_HIT diverges (bug reproduced); guard refused %llu "
                    "captures, A_FULL_HIT == A_COLD\n",
                    region_kind_name(g.L.regions[size_t(victim)].kind), g.L.regions[size_t(victim)].layer,
                    static_cast<unsigned long long>(fixed.stats.rank_mismatches));
    }

    // 5. Fault class: a restore upload lost on one rank. Pre-fix it decodes from a half-restored rank; with the
    //    read-back the restore fails and the request prefills from 0 (exact).
    {
        Faults f;
        f.lost_upload_rank = 2;
        f.lost_upload_region = g.win[21];
        const AbaResult bad = run_aba(g, f, /*guard=*/false, true, "", false);
        CHECK(!(bad.full_a == bad.cold_a));
        const AbaResult fixed = run_aba(g, f, /*guard=*/true, true, "", false);
        CHECK(fixed.full_a == fixed.cold_a && fixed.partial_b == fixed.ref_b);
        CHECK(fixed.stats.restore_verify_failures >= 1u && fixed.plan_a.anchor_tokens == 0u);
        std::printf("live aba fault lost upload rank 2 win L21: unverified restore diverges; read-back caught %llu "
                    "restores -> full prefill, exact\n",
                    static_cast<unsigned long long>(fixed.stats.restore_verify_failures));
    }

    // 6. Fault class: Engram history not seeded on restore while an unrelated request left its tokens in the
    //    process-global planner history. B is the unrelated request here only for [384, 410): its prefix equals A's,
    //    so the lookback at 384 is unaffected -- the live A/B/A sequence CANNOT expose this class (documented below).
    {
        const AbaResult r = run_aba(g, {}, true, /*seed_engram=*/false, "", false);
        CHECK(r.full_a == r.cold_a);
    }

    CHECK(vm_swap_kb() == 0u);
    std::printf("live aba: VmSwap=%llu kB\n", static_cast<unsigned long long>(vm_swap_kb()));
}
}  // namespace liveaba

int main() {
    setenv("VJ_AQL_PREBAKED", "1", 1);
    const std::filesystem::path base = std::filesystem::current_path() / ("trifecta_prefix_" + std::to_string(long(::getpid())));
    prefixemu::run_multiturn(base / "persist");
    prefixemu::run_decode_capture();
    prefixemu::run_disk_budget(base / "budget");
    liveaba::run(base / "live_aba");
    std::error_code ec;
    std::filesystem::remove_all(base, ec);

    engramtest::budget();
    engramtest::row_lru_cap();
    const std::string tables = engramtest::find_tables();
    if (tables.empty()) {
        std::printf("SKIP engram planner/host: tests/data/engram_hash_tables.bin not found\n");
    } else {
        engramtest::planner_seed(tables);
        engramtest::host_hit_path(tables);
    }

    vegajet::kfd::CachingTrifectaCpuTest::run();
    templcache::bucketed();

    if (fails) {
        std::printf("test_caching_trifecta_cpu: %d FAILED\n", fails);
        return 1;
    }
    std::printf("test_caching_trifecta_cpu: OK (prefix multi-turn/restart/rollback parity, engram budget + zero-sync "
                "hits, DSpark reuse=1 + verify M=2..6 resident)\n");
    return 0;
}
