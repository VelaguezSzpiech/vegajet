// SPDX-License-Identifier: AGPL-3.0-only
// CPU unit test for the single-copy DS4.1 12 GiB prefix KV cache (core/prefix_cache_12g).
//
// Proves:
//   * the exact DS4.1 KV layout audit (4 KV-source layers [2,8,14,20], 40 SWA window rings, per-token bytes,
//     128K / 1M state sizes) and the 12 GiB default/hard cap;
//   * 128-bit chunk hashing + exact token compare: full hit, divergence inside a chunk, branch sharing, short prompt;
//   * exact save/restore byte integrity for cmp + ikey + pool + 128-token win state (no byte drift);
//   * LRU eviction under the capacity cap (oldest leaf dropped, recently matched chunk retained);
//   * persistent NVMe spill: spilled chunks/anchors remain restorable byte-identically while RAM stays under the cap;
//   * window-anchor fallback returns a shallower anchor when the matched node's window was evicted, so the caller
//     replays the remaining <=128-token SWA chunks.
#include "core/prefix_cache_12g.hpp"
#include "core/ds41_chat.hpp"
#include "core/prefill_planner.hpp"
#include "core/committed_loop_guard.hpp"
#include "core/vm_host_stage.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace vegajet::prefix12g;

namespace {

int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

// Exact DS4.1-Flash-1214 recipe-d KV layout from the checkpoint config and vm_engine.cpp csa_layers:
//   compress_ratios: layers 2..19 = 2, layers 20..39 = 1; kv_source_layer_ids = [2, 8, 14, 20]
//   * Window: one 128-slot ring per backbone layer, 128 * 528 B = 67,584 B each (40 layers = 2,703,360 B)
//   * Cmp   : 288 B row per compressed group (S/ratio rows) -> 720 B/token over the 4 sources
//   * Ikey  : 128 FP32 = 512 B row per compressed group -> 1,280 B/token over the 4 sources
//   * Pool  : 2 x 2 x 512 FP32 = 8,192 B per source (shape/state snapshot; constant, not per token)
Layout make_ds41_layout(uint32_t ctx, bool with_window = true) {
    Layout L;
    L.chunk_tokens = kChunkTokens;
    const auto rows = [&](uint32_t ratio) -> uint64_t {
        return (uint64_t(ctx) + ratio - 1u) / ratio;
    };
    if (with_window) {
        for (uint32_t layer = 0; layer < 40u; ++layer) {
            RegionSpec w;
            w.kind = RegionKind::Window;
            w.layer = layer;
            w.ratio = 1;
            w.win_slots = 128;
            w.bytes = 128ull * 528ull;
            L.regions.push_back(w);
        }
    }
    const uint32_t sources[4] = {2, 8, 14, 20};
    const uint32_t ratios[4] = {2, 2, 2, 1};
    for (int i = 0; i < 4; ++i) {
        const uint32_t layer = sources[i], ratio = ratios[i];
        RegionSpec cmp;
        cmp.kind = RegionKind::Cmp;
        cmp.layer = layer;
        cmp.ratio = ratio;
        cmp.row_stride = 288;
        cmp.bytes = rows(ratio) * 288ull;
        L.regions.push_back(cmp);
        RegionSpec ikey;
        ikey.kind = RegionKind::Ikey;
        ikey.layer = layer;
        ikey.ratio = ratio;
        ikey.row_stride = 512;
        ikey.bytes = rows(ratio) * 512ull;
        L.regions.push_back(ikey);
        RegionSpec pool;
        pool.kind = RegionKind::Pool;
        pool.layer = layer;
        pool.ratio = ratio;
        // kv_comp_fused and ratio-2 CsaPool allocate the full 2 KiB x 4 = 8,192 B pool per source.
        pool.bytes = 8192ull;
        L.regions.push_back(pool);
    }
    return L;
}

struct FakeState {
    std::vector<std::vector<uint8_t>> reg;

    explicit FakeState(const Layout& L) {
        reg.resize(L.regions.size());
        for (size_t i = 0; i < L.regions.size(); ++i) reg[i].assign(static_cast<size_t>(L.regions[i].bytes), 0u);
    }
    void fill(uint64_t seed) {
        for (size_t i = 0; i < reg.size(); ++i) {
            uint64_t x = seed ^ (uint64_t(i + 1) * 0x9E3779B97F4A7C15ull);
            for (uint8_t& b : reg[i]) {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                b = static_cast<uint8_t>(x >> 24);
            }
        }
    }
    void zero() {
        for (auto& r : reg) std::fill(r.begin(), r.end(), 0u);
    }
    StateIO io() {
        StateIO s;
        s.read = [this](size_t ri, uint64_t off, uint8_t* dst, size_t n, std::string* why) -> bool {
            if (ri >= reg.size() || off + n > reg[ri].size()) {
                if (why) *why = "fake read out of range";
                return false;
            }
            std::memcpy(dst, reg[ri].data() + off, n);
            return true;
        };
        s.write = [this](size_t ri, uint64_t off, const uint8_t* src, size_t n, std::string* why) -> bool {
            if (ri >= reg.size() || off + n > reg[ri].size()) {
                if (why) *why = "fake write out of range";
                return false;
            }
            std::memcpy(reg[ri].data() + off, src, n);
            return true;
        };
        return s;
    }
};

std::vector<int32_t> make_prompt(uint32_t n, uint64_t seed) {
    std::vector<int32_t> p(n);
    uint64_t x = seed;
    for (uint32_t i = 0; i < n; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        p[i] = static_cast<int32_t>(3u + (x % 100000u));
    }
    return p;
}

void test_layout_and_cap() {
    Layout L = make_ds41_layout(1048576u);
    std::string err;
    CHECK(L.validate(&err));
    CHECK(L.compressed_per_token_bytes() == 720u + 1280u);  // cmp 720 + ikey 1280 = 2000 B/token
    CHECK(L.fixed_state_bytes() == 40ull * 128ull * 528ull + 4ull * 8192ull);
    // Exact state bytes for the audited DS4.1 config.
    const uint64_t b128k = L.bytes_at(131072u);
    const uint64_t b1m = L.bytes_at(1048576u);
    CHECK(b128k == 2000ull * 131072ull + 40ull * 128ull * 528ull + 4ull * 8192ull);
    CHECK(b1m == 2000ull * 1048576ull + 40ull * 128ull * 528ull + 4ull * 8192ull);
    std::printf("DS4.1 KV audit: compressed=2000 B/tok (cmp 720 + ikey 1280), fixed=2,736,128 B "
                "(win 40x128x528 + pool 4x8192); state@128K=%llu B (%.1f MiB), @1M=%llu B (%.1f MiB)\n",
                static_cast<unsigned long long>(b128k), b128k / 1048576.0,
                static_cast<unsigned long long>(b1m), b1m / 1048576.0);
    std::printf("layout: %s\n", L.summary().c_str());

    // Default and hard caps are strictly <= 12 GiB.
    CHECK(kDefaultCapBytes == 12ull * kGiB && kHardCapBytes == 12ull * kGiB);
    CHECK(parse_cache_gib_bytes(nullptr) == kDefaultCapBytes);
    CHECK(parse_cache_gib_bytes("12") == kDefaultCapBytes);
    CHECK(parse_cache_gib_bytes("64") == kHardCapBytes);
    CHECK(parse_cache_gib_bytes("0.5") == kGiB / 2ull);
    CHECK(parse_cache_gib_bytes("not-a-number") == kDefaultCapBytes);
    PrefixCache c(L, 64ull * kGiB, "");
    CHECK(c.capacity_bytes() == kHardCapBytes);
    CHECK(parse_spill_dir(nullptr).empty());
    CHECK(parse_spill_dir("1") == std::string(kDefaultSpillDir));
    CHECK(parse_spill_dir("/tmp/x") == std::string("/tmp/x"));
    CHECK(parse_spill_dir("off").empty());
    // Zero-flag default: persistent spill ON at the default root; VJ_PREFIX_CACHE_DIR overrides; "0" opts out.
    CHECK(resolve_spill_dir(nullptr, nullptr) == std::string(kDefaultSpillDir));
    CHECK(resolve_spill_dir("", "") == std::string(kDefaultSpillDir));
    CHECK(resolve_spill_dir("/x/prefix", nullptr) == std::string("/x/prefix"));
    CHECK(resolve_spill_dir("/x/prefix", "0").empty());
    CHECK(resolve_spill_dir(nullptr, "off").empty());
    CHECK(resolve_spill_dir(nullptr, "/y") == std::string("/y"));
    CHECK(resolve_spill_dir("/x", "/y") == std::string("/x"));
    // Disk budget never eats the reserve headroom of the spill volume.
    CHECK(effective_disk_cap(64ull * kGiB, 1ull * kGiB, 0, 16ull * kGiB) == 0u);
    CHECK(effective_disk_cap(64ull * kGiB, 100ull * kGiB, 0, 16ull * kGiB) == 64ull * kGiB);
    CHECK(effective_disk_cap(64ull * kGiB, 20ull * kGiB, 10ull * kGiB, 16ull * kGiB) == 14ull * kGiB);
}

void test_hash_matching_and_branches() {
    const uint32_t ctx = 2048u;
    Layout L = make_ds41_layout(ctx);
    FakeState st(L);
    st.fill(0x1234u);
    StateIO io = st.io();
    PrefixCache c(L, kHardCapBytes, "");

    const auto prompt = make_prompt(1024u, 0xabcdu);  // 8 chunks
    std::string why;
    for (uint32_t off = 0; off < 1024u; off += kChunkTokens)
        CHECK(c.save_chunk(prompt.data(), 1024u, off, io, /*capture_window=*/true, &why));

    Match m = c.match(prompt.data(), 1024u);
    CHECK(m.chunks == 8u && m.tokens == 1024u);
    // Prompt longer than the cached prefix: matches all 8 full chunks, ignores the partial tail.
    auto longer = prompt;
    longer.push_back(77);
    m = c.match(longer.data(), static_cast<uint32_t>(longer.size()));
    CHECK(m.chunks == 8u && m.tokens == 1024u);
    // Divergence inside chunk 3 (tokens 384..511): exact match stops at 3 chunks.
    auto div = prompt;
    div[400] ^= 0x55;
    m = c.match(div.data(), static_cast<uint32_t>(div.size()));
    CHECK(m.chunks == 3u && m.tokens == 384u);
    // Short prompt ending mid-chunk: only full 128-token chunks count.
    m = c.match(prompt.data(), 500u);
    CHECK(m.chunks == 3u && m.tokens == 384u);
    // A colliding-looking tail token change in chunk 0 stops at 0.
    auto bad = prompt;
    bad[0] ^= 1;
    m = c.match(bad.data(), static_cast<uint32_t>(bad.size()));
    CHECK(m.chunks == 0u && m.tokens == 0u);

    // Branch sharing the first two chunks, diverging at chunk 2.
    auto branch = prompt;
    branch[256] ^= 0x77;
    CHECK(c.save_chunk(branch.data(), 1024u, 256u, io, true, &why));
    CHECK(c.save_chunk(branch.data(), 1024u, 384u, io, true, &why));
    m = c.match(branch.data(), 1024u);
    CHECK(m.chunks == 4u && m.tokens == 512u);
    m = c.match(prompt.data(), 1024u);
    CHECK(m.chunks == 8u && m.tokens == 1024u);
    CHECK(c.check_invariants());
    CHECK(c.stats().saved_chunks == 10u);  // 8 original + 2 branch chunks
    CHECK(c.stats().saved_windows == 10u);
}

void test_save_restore_byte_integrity() {
    const uint32_t ctx = 1024u;  // 8 chunks
    Layout L = make_ds41_layout(ctx);
    FakeState st(L);
    st.fill(0xC0FFEEu);
    StateIO io = st.io();
    PrefixCache c(L, kHardCapBytes, "");

    const auto prompt = make_prompt(1024u, 0xBEEFu);
    std::string why;
    for (uint32_t off = 0; off < 1024u; off += kChunkTokens)
        CHECK(c.save_chunk(prompt.data(), 1024u, off, io, true, &why));
    const FakeState original = st;

    // Destroy the device-side state and restore from cache.
    st.zero();
    bool before_called = false;
    RestorePlan plan;
    CHECK(c.restore(prompt.data(), 1024u, io,
                    [&](std::string*) { before_called = true; return true; }, &plan, &why));
    CHECK(before_called);
    CHECK(plan.matched_chunks == 8u && plan.matched_tokens == 1024u);
    CHECK(plan.anchor_chunks == 8u && plan.anchor_tokens == 1024u);
    CHECK(plan.has_window_anchor);

    // Every byte the cache promises to own must be bit-identical after restore.
    uint64_t compared = 0;
    for (size_t ri = 0; ri < L.regions.size(); ++ri) {
        const RegionSpec& r = L.regions[ri];
        uint64_t off = 0, len = 0;
        if (r.kind == RegionKind::Window) {
            off = 0;
            len = r.bytes;
        } else if (r.kind == RegionKind::Pool) {
            off = 0;
            len = r.bytes;
        } else {
            off = 0;
            len = (uint64_t(1024u) / r.ratio) * r.row_stride;
        }
        if (len == 0) continue;
        CHECK(off + len <= original.reg[ri].size());
        CHECK(std::memcmp(original.reg[ri].data() + off, st.reg[ri].data() + off, static_cast<size_t>(len)) == 0);
        compared += len;
    }
    // Covered state = compressed rows (2000 B/token * 1024) + all fixed window/pool state.
    const uint64_t expected_compared = 2000ull * 1024ull + L.fixed_state_bytes();
    CHECK(compared == expected_compared);
    std::printf("save/restore byte integrity: %llu bytes exact (0 mismatches)\n",
                static_cast<unsigned long long>(compared));

    // A matched node whose window was evicted must fall back to a shallower anchor and report it so the caller
    // replays the remaining <=128-token SWA chunks. Window-only layout makes the byte accounting deterministic.
    Layout tiny;
    tiny.chunk_tokens = kChunkTokens;
    for (uint32_t layer = 0; layer < 1u; ++layer) {
        RegionSpec w;
        w.kind = RegionKind::Window;
        w.layer = layer;
        w.ratio = 1;
        w.win_slots = 128;
        w.bytes = 64;
        tiny.regions.push_back(w);
    }
    FakeState tiny_st(tiny);
    tiny_st.fill(0x77u);
    StateIO tiny_io = tiny_st.io();
    // 4 nodes without windows + 2 window blobs: saves 3 chunks, then a 4th branch evicts the two LRU windows
    // (A1, A2) while keeping A0's recently touched window.
    PrefixCache tight(tiny, 4ull * (128ull * 4ull + 64ull) - 128ull, "");
    const auto pa = make_prompt(384u, 0x1111u);
    for (uint32_t off = 0; off < 384u; off += kChunkTokens)
        CHECK(tight.save_chunk(pa.data(), 384u, off, tiny_io, true, &why));
    CHECK(tight.match(pa.data(), 128u).chunks == 1u);  // touch A0 only
    const auto pb = make_prompt(128u, 0x9999u);
    CHECK(tight.save_chunk(pb.data(), 128u, 0, tiny_io, true, &why));
    RestorePlan p2;
    CHECK(tight.restore(pa.data(), 384u, tiny_io, nullptr, &p2, &why));
    CHECK(p2.matched_chunks == 3u);
    CHECK(p2.anchor_chunks == 1u && p2.anchor_tokens == 128u);  // deepest surviving window anchor
    CHECK(tight.check_invariants());
}

void test_lru_eviction_under_cap() {
    // Capacity accounting uses the same code under the default 12 GiB cap; this test uses a scaled cap so the
    // LRU semantics are exercised in host RAM without allocating 12 GiB.
    Layout L = make_ds41_layout(2048u, /*with_window=*/false);
    const uint64_t per_chunk = L.chunk_data_bytes() + uint64_t(kChunkTokens) * sizeof(int32_t);
    const uint64_t cap = per_chunk * 4ull;
    FakeState st(L);
    st.fill(0x99u);
    StateIO io = st.io();
    PrefixCache c(L, cap, "");
    CHECK(c.capacity_bytes() == cap);

    std::string why;
    std::vector<std::vector<int32_t>> prompts;
    for (int i = 0; i < 5; ++i) {
        prompts.push_back(make_prompt(128u, 1000ull + static_cast<uint64_t>(i)));
    }
    // Cache 4 distinct one-chunk prompts; each is a root child, so leaves are the 4 branches.
    for (int i = 0; i < 4; ++i) CHECK(c.save_chunk(prompts[i].data(), 128u, 0, io, false, &why));
    CHECK(c.stats().nodes == 4u);
    CHECK(c.bytes_used() <= cap);
    // Touch prompt 0 so prompt 1 is LRU.
    Match m = c.match(prompts[0].data(), 128u);
    CHECK(m.chunks == 1u);
    // Adding prompt 4 must evict exactly the LRU leaf (prompt 1), keeping prompts 0/2/3.
    CHECK(c.save_chunk(prompts[4].data(), 128u, 0, io, false, &why));
    CHECK(c.stats().nodes == 4u);
    CHECK(c.stats().evicted_chunks >= 1u);
    CHECK(c.bytes_used() <= cap);
    CHECK(c.match(prompts[0].data(), 128u).chunks == 1u);
    CHECK(c.match(prompts[1].data(), 128u).chunks == 0u);
    CHECK(c.match(prompts[2].data(), 128u).chunks == 1u);
    CHECK(c.match(prompts[3].data(), 128u).chunks == 1u);
    CHECK(c.match(prompts[4].data(), 128u).chunks == 1u);
    CHECK(c.check_invariants());

    // A single chain larger than the cap must fail closed, never breach the cap.
    PrefixCache tiny(L, per_chunk, "");
    const auto chain = make_prompt(512u, 4242u);
    bool ok0 = tiny.save_chunk(chain.data(), 512u, 0, io, false, &why);
    bool ok1 = tiny.save_chunk(chain.data(), 512u, 128u, io, false, &why);
    CHECK(ok0 && !ok1);
    CHECK(tiny.bytes_used() <= tiny.capacity_bytes());
    CHECK(tiny.check_invariants());
    std::printf("LRU eviction: cap=%llu B, used=%llu B, evicted=%llu chunks, nodes=%u (invariants OK)\n",
                static_cast<unsigned long long>(cap), static_cast<unsigned long long>(c.bytes_used()),
                static_cast<unsigned long long>(c.stats().evicted_chunks), c.stats().nodes);
}

void test_protected_lru() {
    const char* env = std::getenv("VJ_PREFIX_CACHE_PROTECTED_LRU");
    const std::string original = env ? env : "";
    const bool was_set = env != nullptr;
    // Scale the chunk geometry to replay 1M tokens with inexpensive CPU state. Only the repo
    // boundary and the end of each tool response have windows (sparse checkpoint capture).
    constexpr uint32_t common = 1u << 20, tail = common / 4;
    Layout L;
    L.chunk_tokens = 4096;
    L.regions = {{RegionKind::Window, 0, 1, 8, 128, 1024},
                 {RegionKind::Cmp, 0, 128, 8, 0, (common + tail) / 128 * 8}};
    const uint64_t cap = 2 * (L.bytes_at(common) + common * sizeof(int32_t)) + 8192;
    const auto prefix = make_prompt(common, 123);
    for (bool enabled : {false, true}) {
        CHECK(::setenv("VJ_PREFIX_CACHE_PROTECTED_LRU", enabled ? "1" : "0", 1) == 0);
        PrefixCache c(L, cap);
        FakeState src(L), dst(L);
        src.fill(123);
        auto in = src.io(), out = dst.io();
        std::string why;
        CHECK(c.save_committed(prefix.data(), common, in, 0, &why));
        CHECK(c.save_committed(prefix.data(), common, in, 0, &why));
        CHECK(c.match(prefix.data(), common).tokens == common);
        CHECK(c.stats().protected_entries == 0);  // neither capture walks nor probes promote
        auto request = prefix;
        request.resize(common + tail);
        unsigned misses = 0;
        for (unsigned i = 0; i < 12; ++i) {
            auto unique = make_prompt(tail, 700 + i);
            std::copy(unique.begin(), unique.end(), request.begin() + common);
            RestorePlan p;
            dst.zero();
            CHECK(c.restore(request.data(), common + tail, out, nullptr, &p, &why));
            if (!p.anchor_tokens) ++misses;
            if (enabled || !i) {
                CHECK(p.anchor_tokens == common);
                CHECK(dst.reg[0] == src.reg[0]);
                CHECK(std::memcmp(dst.reg[1].data(), src.reg[1].data(), common / 128 * 8) == 0);
            }
            // Make each tool's window different; never save the common checkpoint again.
            std::fill(src.reg[0].begin(), src.reg[0].end(), uint8_t(i));
            CHECK(c.save_committed(request.data(), common + tail, in, 0, &why));
            src.fill(123);
            CHECK(c.bytes_used() <= cap && c.check_invariants());
            const auto s = c.stats();
            CHECK(s.protected_entries <= s.nodes / 2 && s.protected_bytes <= cap / 2);
            if (enabled && !i) CHECK(s.protected_entries == common / L.chunk_tokens / 2);
        }
        RestorePlan p;
        CHECK(c.restore(prefix.data(), common, out, nullptr, &p, &why));
        CHECK(p.anchor_tokens == (enabled ? common : 0u));
        CHECK(enabled ? misses == 0 : misses > 0);
        CHECK(c.stats().evicted_chunks > 0 && c.stats().spill_reads == 0);
        std::printf("1M repo prefix (%s): cap=%llu, misses=%u/12, final RAM hit=%u tokens\n",
                    enabled ? "protected" : "plain", static_cast<unsigned long long>(cap), misses, p.anchor_tokens);
    }

    // Root turns A and AB each own their rows (rows of another entry could come from another run). Hit AB, A, C in order: AB must demote.
    Layout turns;
    turns.regions = {{RegionKind::Window, 0, 1, 8, 128, 1024}, {RegionKind::Cmp, 0, 1, 8, 0, 1024}};
    FakeState ts(turns);
    auto tio = ts.io();
    const uint64_t short_bytes = 1024 + 12 * (sizeof(int32_t) + 8);
    const uint64_t long_bytes = 1024 + 24 * (sizeof(int32_t) + 8);
    PrefixCache chat(turns, short_bytes + 3 * long_bytes);
    auto ab = make_prompt(24, 1), other = make_prompt(24, 2), cold = make_prompt(24, 3);
    std::string err;
    auto save = [&](const std::vector<int32_t>& ids, uint32_t len) {
        CHECK(chat.save_committed(ids.data(), len, tio, 0, &err, true));
    };
    auto hit = [&](const std::vector<int32_t>& ids, uint32_t len) {
        RestorePlan plan;
        CHECK(chat.restore(ids.data(), len, tio, nullptr, &plan, &err));
        CHECK(plan.anchor_tokens == len);
    };
    save(ab, 12);
    save(ab, 24);
    save(other, 24);
    save(cold, 24);
    CHECK(chat.bytes_used() == chat.capacity_bytes());
    hit(ab, 24);
    hit(ab, 12);
    CHECK(chat.stats().protected_bytes == short_bytes + long_bytes);
    hit(other, 24);
    CHECK(chat.stats().protected_entries == 2 && chat.stats().protected_bytes == short_bytes + long_bytes);
    CHECK(chat.match(cold.data(), 24).tokens == 24);
    save(make_prompt(24, 4), 24);
    CHECK(chat.match(cold.data(), 24).tokens == 24 && chat.match(ab.data(), 24).tokens == 12);  // the demoted AB goes: no entry lends rows to A
    hit(ab, 12);
    CHECK(chat.check_invariants());

    // Isolate the byte bound: one large checkpoint plus three row-only nodes. The checkpoint
    // would fit the entry quota but is larger than half the RAM budget by itself.
    Layout heavy;
    heavy.regions = {{RegionKind::Window, 0, 1, 32, 128, 4096}};
    FakeState state(heavy);
    auto io = state.io();
    PrefixCache c(heavy, 4096 + 4 * 512);
    std::string why;
    for (unsigned i = 0; i < 4; ++i)
        CHECK(c.save_chunk(make_prompt(128, 50 + i).data(), 128, 0, io, i == 0, &why));
    RestorePlan p;
    CHECK(c.restore(make_prompt(128, 50).data(), 128, io, nullptr, &p, &why));
    CHECK(p.anchor_tokens == 128 && c.stats().protected_entries == 0 && c.check_invariants());
    if (was_set) ::setenv("VJ_PREFIX_CACHE_PROTECTED_LRU", original.c_str(), 1);
    else ::unsetenv("VJ_PREFIX_CACHE_PROTECTED_LRU");
}

void test_nvme_spill() {
    Layout L = make_ds41_layout(1024u, /*with_window=*/false);
    const uint64_t per_chunk = L.chunk_data_bytes() + uint64_t(kChunkTokens) * sizeof(int32_t);
    const uint64_t cap = per_chunk * 2ull;  // 4 chunks of prompt -> 2 chunks must spill
    const std::filesystem::path dir = std::filesystem::current_path() / "prefix_cache_12g_spill_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    FakeState st(L);
    st.fill(0xD00Du);
    StateIO io = st.io();
    PersistOptions po;
    po.namespace_tag = "test_prefix_cache_12g";
    po.disk_cap_bytes = 1ull << 30;
    po.disk_free_reserve_bytes = 0;  // tiny test records: do not depend on the build volume's free space
    po.load_existing = false;
    po.async_writer = false;
    PrefixCache c(L, cap, dir.string(), po);
    CHECK(c.persistent());
    const auto prompt = make_prompt(512u, 0x5151u);
    std::string why;
    for (uint32_t off = 0; off < 512u; off += kChunkTokens)
        CHECK(c.save_chunk(prompt.data(), 512u, off, io, true, &why));
    CHECK(c.stats().nodes == 4u);
    CHECK(c.stats().spilled_chunks >= 1u);
    CHECK(c.bytes_used() <= cap);
    const FakeState original = st;
    st.zero();
    RestorePlan plan;
    CHECK(c.restore(prompt.data(), 512u, io, nullptr, &plan, &why));
    CHECK(plan.anchor_chunks == 4u && plan.anchor_tokens == 512u);
    CHECK(c.stats().spill_reads >= 1u);
    // Compare restored compressed slices byte-for-byte.
    for (size_t ri = 0; ri < L.regions.size(); ++ri) {
        const RegionSpec& r = L.regions[ri];
        if (r.kind != RegionKind::Cmp && r.kind != RegionKind::Ikey) continue;
        const uint64_t len = (uint64_t(512u) / r.ratio) * r.row_stride;
        CHECK(std::memcmp(original.reg[ri].data(), st.reg[ri].data(), static_cast<size_t>(len)) == 0);
    }
    CHECK(c.check_invariants());
    std::printf("NVMe spill: %llu chunks spilled, %llu spill reads, RAM used=%llu B <= cap=%llu B, restore exact\n",
                static_cast<unsigned long long>(c.stats().spilled_chunks),
                static_cast<unsigned long long>(c.stats().spill_reads),
                static_cast<unsigned long long>(c.bytes_used()),
                static_cast<unsigned long long>(cap));
    c.clear();
    std::filesystem::remove_all(dir, ec);
}


// W83 single-copy guard: the cache stores ONE copy (rank 0) and broadcasts it on restore. A capture whose bytes differ on
// any other rank must be refused (no anchor can ever overwrite a rank with foreign state), and a restore whose read-back
// differs on any rank must fail so the caller prefills from 0.
void test_single_copy_guard() {
    const Layout L = make_ds41_layout(4096);
    std::string why;
    const std::vector<int32_t> prompt = make_prompt(256, 0xC0FFEE);
    // Three ranks; rank 2 holds one differing byte in the pool of source layer 8 (a sharded buffer mistaken for a
    // replicated one).
    std::vector<FakeState> ranks(3, FakeState(L));
    for (auto& r : ranks) r.fill(77);
    size_t pool8 = 0;
    for (size_t i = 0; i < L.regions.size(); ++i)
        if (L.regions[i].kind == RegionKind::Pool && L.regions[i].layer == 8u) pool8 = i;
    ranks[2].reg[pool8][4100] ^= 0x01;
    auto guarded_io = [&]() {
        StateIO io = ranks[0].io();
        io.write = [&](size_t ri, uint64_t off, const uint8_t* src, size_t n, std::string* w) {
            for (auto& r : ranks) {
                StateIO one = r.io();
                if (!one.write(ri, off, src, n, w)) return false;
            }
            return true;
        };
        io.ranks = 3;
        io.verify_restore = true;
        io.read_rank = [&](uint32_t t, size_t ri, uint64_t off, uint8_t* dst, size_t n, std::string* w) {
            StateIO one = ranks[t].io();
            return one.read(ri, off, dst, n, w);
        };
        return io;
    };
    {
        PrefixCache c(L, 1ull << 30);
        StateIO io = guarded_io();
        why.clear();
        CHECK(!c.save_chunk(prompt.data(), 256u, 0u, io, true, &why));
        CHECK(why.find("rank-divergent: rank 2 region") == 0 && why.find("(pool L8)") != std::string::npos);
        CHECK(c.stats().rank_mismatches == 1u);
        RestorePlan plan;
        CHECK(c.restore(prompt.data(), 256u, io, nullptr, &plan, &why));
        CHECK(plan.anchor_tokens == 0u);  // nothing restorable was stored: the caller prefills from 0
        // Unguarded (pre-W83 behaviour): the same capture is accepted and a restore broadcasts rank 0's pool to rank 2.
        StateIO plain = io;
        plain.read_rank = nullptr;
        plain.ranks = 1;
        plain.verify_restore = false;
        CHECK(c.save_chunk(prompt.data(), 256u, 0u, plain, true, &why));
        const std::vector<uint8_t> rank2_pool = ranks[2].reg[pool8];
        CHECK(c.restore(prompt.data(), 256u, plain, nullptr, &plan, &why) && plan.anchor_tokens == 128u);
        CHECK(ranks[2].reg[pool8] != rank2_pool);  // rank 2 silently overwritten with rank 0's bytes
    }
    // Restore read-back: a write that never lands on rank 1 fails the restore.
    {
        for (auto& r : ranks) r.fill(91);
        PrefixCache c(L, 1ull << 30);
        StateIO io = guarded_io();
        CHECK(c.save_chunk(prompt.data(), 256u, 0u, io, true, &why));
        for (auto& r : ranks) r.zero();
        StateIO lossy = io;
        lossy.write = [&](size_t ri, uint64_t off, const uint8_t* src, size_t n, std::string* w) {
            for (size_t t = 0; t < ranks.size(); ++t) {
                if (t == 1 && L.regions[ri].kind == RegionKind::Window && L.regions[ri].layer == 33u) continue;
                StateIO one = ranks[t].io();
                if (!one.write(ri, off, src, n, w)) return false;
            }
            return true;
        };
        RestorePlan plan;
        why.clear();
        CHECK(!c.restore(prompt.data(), 256u, lossy, nullptr, &plan, &why));
        CHECK(why.find("restore read-back mismatch: rank-divergent: rank 1") == 0);
        CHECK(c.stats().restore_verify_failures == 1u);
        for (auto& r : ranks) r.zero();
        CHECK(c.restore(prompt.data(), 256u, io, nullptr, &plan, &why) && plan.anchor_tokens == 128u);
        CHECK(ranks[1].reg == ranks[0].reg && ranks[2].reg == ranks[0].reg);
    }
    std::printf("single-copy guard: rank-divergent capture refused (pool L8 rank 2), unguarded restore overwrites "
                "rank 2 (bug class reproduced), lost upload caught by restore read-back\n");
}

// W85: exact live 40L win L0 is 128 slots x 528 B = 67,584 B = 66 staging tiles of 1024 B. The broadcast restore
// staging template used to reserve only 64 tiles and ignore tile() failure, silently dropping bytes [65536,67584)
// (the live read-back reported "differs ... at byte 65536 of a 67584 B range"). This covers the tile boundary, the
// atomic staging refusal, and full 67,584 B save/restore/read-back parity on 3 ranks (including the diagnostic).
void test_67584_window_region_staging_and_parity() {
    Layout L;
    L.chunk_tokens = kChunkTokens;
    RegionSpec w;
    w.kind = RegionKind::Window;
    w.layer = 0;
    w.ratio = 1;
    w.win_slots = 128;
    w.bytes = 128ull * 528ull;
    L.regions.push_back(w);
    std::string err;
    CHECK(L.validate(&err));
    CHECK(L.regions[0].bytes == 67584ull);
    CHECK(L.regions[0].bytes > 65536ull);
    CHECK(L.regions[0].bytes == 66ull * 1024ull);

    // Staging contract: 66 tiles require a 66-tile reservation. A 64-tile template refuses atomically (no 64 KiB
    // truncation left in the tile list); the full reservation covers every byte including [65536,67584).
    {
        using namespace vegajet::vmengine;
        std::vector<uint8_t> payload(67584u, 0x5Au);
        std::vector<uint8_t> slice(128u * 1024u, 0u);
        RankStage under;
        under.reserve(64, 8);
        CHECK(!under.stage_payload(0x10000ull, payload.size(), 0, slice.data(), slice.size(), payload.data()));
        CHECK(under.used == 0u && under.tile_count() == 0u);
        RankStage full;
        full.reserve(66, 8);
        CHECK(full.stage_payload(0x10000ull, payload.size(), 0, slice.data(), slice.size(), payload.data()));
        CHECK(full.used == payload.size() && full.tile_count() == 66u);
        size_t covered = 0;
        for (const auto& rec : full.tiles()) {
            CHECK(rec.dst == 0x10000ull + covered);
            CHECK(uint64_t(rec.dwords) * 4u <= kStageTileBytes);
            covered += size_t(rec.dwords) * 4u;
        }
        CHECK(covered == payload.size());
        CHECK(full.tiles()[64].dst == 0x10000ull + 65536ull);
    }

    std::vector<FakeState> ranks(3, FakeState(L));
    for (auto& r : ranks) r.fill(0x67584u);
    const auto prompt = make_prompt(256u, 0x123456u);
    std::string why;
    auto make_io = [&](bool lose_tail) {
        StateIO io = ranks[0].io();
        io.read = [&](size_t ri, uint64_t off, uint8_t* dst, size_t n, std::string* ew) -> bool {
            if (ri >= L.regions.size() || off + n > ranks[0].reg[ri].size()) {
                if (ew) *ew = "rank0 read oob";
                return false;
            }
            std::memcpy(dst, ranks[0].reg[ri].data() + off, n);
            return true;
        };
        io.write = [&, lose_tail](size_t ri, uint64_t off, const uint8_t* src, size_t n, std::string* ew) -> bool {
            if (ri >= L.regions.size() || off + n > L.regions[ri].bytes) {
                if (ew) *ew = "write oob";
                return false;
            }
            using vegajet::vmengine::RankStage;
            using vegajet::vmengine::kStageTileBytes;
            const size_t tiles = (n + kStageTileBytes - 1) / kStageTileBytes;
            const size_t hint = std::max<size_t>(64, std::min<size_t>(tiles, (4u << 20) / kStageTileBytes));
            for (size_t t = 0; t < ranks.size(); ++t) {
                if (lose_tail && n > 65536u) {  // reproduce the pre-fix 64 KiB truncation
                    std::memcpy(ranks[t].reg[ri].data() + off, src, 65536u);
                    continue;
                }
                RankStage stage;
                stage.reserve(hint, 8);
                std::vector<uint8_t> slice(128u * 1024u, 0u);
                const uint64_t dst = 0x100000ull + uint64_t(t) * 0x100000ull;
                if (!stage.stage_payload(dst, n, 0, slice.data(), slice.size(), src)) {
                    std::memcpy(ranks[t].reg[ri].data() + off, src, n);  // direct-upload fallback
                    continue;
                }
                for (const auto& rec : stage.tiles()) {
                    const size_t rel = size_t(rec.dst - dst);
                    if (rel + size_t(rec.dwords) * 4u > n) {
                        if (ew) *ew = "staged tile oob";
                        return false;
                    }
                    std::memcpy(ranks[t].reg[ri].data() + off + rel, slice.data() + rec.src_or_value,
                                size_t(rec.dwords) * 4u);
                }
            }
            return true;
        };
        io.ranks = 3;
        io.verify_restore = true;
        io.verify_capture = true;
        io.read_rank = [&](uint32_t t, size_t ri, uint64_t off, uint8_t* dst, size_t n, std::string* ew) {
            if (t >= ranks.size() || ri >= L.regions.size() || off + n > ranks[t].reg[ri].size()) {
                if (ew) *ew = "rank read oob";
                return false;
            }
            std::memcpy(dst, ranks[t].reg[ri].data() + off, n);
            return true;
        };
        return io;
    };
    {
        PrefixCache c(L, 1ull << 20);
        StateIO io = make_io(false);
        CHECK(c.save_chunk(prompt.data(), 256u, 0u, io, /*capture_window=*/true, &why));
        const std::vector<uint8_t> original = ranks[0].reg[0];
        for (auto& r : ranks) r.zero();
        RestorePlan plan;
        CHECK(c.restore(prompt.data(), 256u, io, nullptr, &plan, &why));
        CHECK(plan.anchor_chunks == 1u && plan.anchor_tokens == 128u);
        for (const auto& r : ranks) CHECK(r.reg[0] == original);
        CHECK(c.stats().restore_verify_failures == 0u);

        // Read-back failure at exactly the old 64 KiB cut names rank 0 vs the host image (not "rank 0 ... rank 0"),
        // and verify_capture=false must not shorten the restore read-back rank list.
        for (auto& r : ranks) r.zero();
        StateIO lossy = make_io(true);
        lossy.verify_capture = false;
        why.clear();
        CHECK(!c.restore(prompt.data(), 256u, lossy, nullptr, &plan, &why));
        CHECK(why.find("restore read-back mismatch: rank-divergent: rank 0 region 0 (win L0) differs from the host "
                       "image at byte 65536 of a 67584 B range at offset 0") == 0);
        CHECK(why.find("differs from rank 0") == std::string::npos);
        CHECK(c.stats().restore_verify_failures == 1u);
        // A clean restore still succeeds after the verified failure.
        for (auto& r : ranks) r.zero();
        CHECK(c.restore(prompt.data(), 256u, io, nullptr, &plan, &why));
        CHECK(plan.anchor_tokens == 128u && ranks[1].reg[0] == original && ranks[2].reg[0] == original);
    }
    std::printf("67584 B (>64 KiB) win L0: 66-tile staging atomic + 3-rank save/restore/read-back parity exact\n");
}
// A causal byte oracle: each row depends on the token AND the previous hidden state. Write ring
// slots in-place, replace pools/hidden, and append only completed compressed groups. Unused rows
// remain zero, so a restore that leaks even a single later row also fails the whole-state compare.
using Ids = std::vector<int32_t>;
Layout chat_layout(uint32_t ctx = 1024) {
    Layout L = make_ds41_layout(ctx);
    L.regions.push_back({RegionKind::Window, 40, 1, 528, 128, 128 * 528});  // DSpark
    L.regions.push_back({RegionKind::Hidden, 0, 1, 0, 0, 4 * 4096 * sizeof(float)});
    return L;
}
void advance(const Layout& L, FakeState& s, const Ids& ids, uint32_t from, uint32_t to, uint32_t depth = 40) {
    for (uint32_t i = from; i < to; ++i) {
        uint64_t h;
        std::memcpy(&h, s.reg.back().data(), sizeof h);
        h = (h ^ uint32_t(ids[i])) * 0x9e3779b97f4a7c15ull + i + 1;
        for (size_t j = 0; j < L.regions.size(); ++j) {
            const auto& r = L.regions[j];
            size_t off = 0, bytes = r.bytes;
            if (r.kind == RegionKind::Window) {
                if (depth < 40 && r.layer >= depth) continue; // includes DSpark ring at L40
                bytes /= r.win_slots;
                off = (i % r.win_slots) * bytes;
            } else if (r.kind == RegionKind::Cmp || r.kind == RegionKind::Ikey) {
                if ((i + 1) % r.ratio) continue;
                bytes = r.row_stride;
                off = (i / r.ratio) * bytes;
            }
            std::memset(s.reg[j].data() + off, int((h >> 16) + j) & 255, bytes);
            std::memcpy(s.reg[j].data() + off, &h, sizeof h);
        }
    }
}
void check_cold(const Layout& L, const FakeState& s, const Ids& ids, uint32_t pos) {
    FakeState cold(L);
    advance(L, cold, ids, 0, pos);
    CHECK(cold.reg == s.reg);
}
void expect_hit(PrefixCache& c, FakeState& s, const Ids& ids, uint32_t expected) {
    const uint32_t n = uint32_t(ids.size());
    CHECK(c.match(ids.data(), n).tokens == expected);
    auto io = s.io();
    RestorePlan p;
    std::string err;
    bool reset = false;
    CHECK(c.restore(ids.data(), n, io, [&](std::string*) { reset = true; s.zero(); return true; }, &p, &err));
    CHECK(reset == (expected != 0));
    CHECK(p.anchor_tokens == expected && p.matched_tokens == expected);
    CHECK(p.anchor_chunks == expected / kChunkTokens);
    if (!expected) return;
    check_cold(c.layout(), s, ids, expected);
    const auto rp = resume_after_restore(p, ids.data(), n, true);
    CHECK(rp.prefix_start == std::min(expected, n - 1));
    CHECK(rp.seed_dspark && rp.dspark_end == rp.prefix_start && rp.dspark_consumed == ids[rp.prefix_start - 1]);
}
// Use real 128-token geometry even in the lightweight CI fixture. Opt in to
// the full DS4.1 + DSpark + hidden sizes without allocating a second 1M slot.
void test_sparse_million() {
    constexpr uint32_t N = 1u << 20;
    const bool full = std::getenv("VJ_TEST_PREFIX_1M_FULL") != nullptr;
    Layout L = full ? chat_layout(N) : Layout{{{RegionKind::Window, 0, 1, 8, 128, 1024},
        {RegionKind::Cmp, 0, 2, 4, 0, N * 2}, {RegionKind::Ikey, 0, 1, 1, 0, N},
        {RegionKind::Pool, 0, 2, 0, 0, 32}, {RegionKind::Hidden, 0, 1, 0, 0, 16}}};
    PrefixCache cache(L, kHardCapBytes);
    Ids ids = make_prompt(N, 31);
    std::vector<uint32_t> turns;
    for (uint32_t base = N - 4096; base < N; base += 512) {
        turns.push_back(base + 128);  // aligned, but not a stride
        ids[turns.back() - 1] = kAssistant;
        turns.push_back(base + 263);  // partial tail, later promoted into a full child
        ids[turns.back() - 1] = kEos;
    }
    uint32_t pos = 0;
    uint64_t fixed_reads = 0, row_reads = 0, written = 0;
    const auto fixed = [&](size_t i) {
        return L.regions[i].kind != RegionKind::Cmp && L.regions[i].kind != RegionKind::Ikey;
    };
    const auto pattern = [&](size_t i, uint32_t end) { return uint8_t(i * 17 + (end ^ (end >> 8))); };
    StateIO io;
    io.read = [&](size_t i, uint64_t off, uint8_t* dst, size_t len, std::string*) {
        CHECK(off + len <= L.regions[i].bytes);
        (fixed(i) ? fixed_reads : row_reads) += len;
        const auto& r = L.regions[i];
        const uint32_t end = fixed(i) ? pos : (off / r.row_stride * r.ratio / kChunkTokens + 1) * kChunkTokens;
        std::memset(dst, pattern(i, end), len);
        return true;
    };
    io.write = [&](size_t i, uint64_t off, const uint8_t* src, size_t len, std::string*) {
        CHECK(off + len <= L.regions[i].bytes);
        written += len;
        const auto& r = L.regions[i];
        const size_t slice = fixed(i) ? len : kChunkTokens / r.ratio * r.row_stride;
        for (size_t j = 0; j < len; j += slice) {
            const auto byte = pattern(i, fixed(i) ? pos : ((off + j) / slice + 1) * kChunkTokens);
            if (!std::all_of(src + j, src + std::min(len, j + slice), [byte](uint8_t b) { return b == byte; }))
                return false;
        }
        return true;
    };
    std::string why;
    SaveCursor cursor(ids);
    while (pos < N) {
        pos += prefill_span(ids.data(), N, pos, kChunkTokens);
        const bool anchor = prefill_anchor_due(ids.data(), N, pos);
        if (pos % kChunkTokens == 0) {
            CHECK(cache.save_chunk(ids.data(), N, pos - kChunkTokens, io, anchor, &why, kAnchorDsparkSeeded, &cursor));
        } else {
            CHECK(anchor && cache.save_committed(ids.data(), pos, io, kAnchorDsparkSeeded, &why, true, &cursor));
        }
        CHECK(!cache.rank_mismatches() && cache.bytes_used() < kHardCapBytes);
    }
    const Stats s = cache.stats();
    CHECK(s.nodes == 8192 && s.saved_chunks == 8192 && s.save_hashes == 8192);
    CHECK(s.saved_windows == 256 + turns.size() && fixed_reads == s.saved_windows * L.fixed_state_bytes());
    CHECK(s.win_bytes == fixed_reads && s.data_bytes == row_reads);  // nothing read twice
    CHECK(row_reads >= 8192 * L.chunk_data_bytes() && row_reads <= (8192 + turns.size()) * L.chunk_data_bytes());
    CHECK(!s.evicted_chunks && !s.evicted_win && cache.check_invariants());
    const auto real = chat_layout(N);
    CHECK(8192 * real.fixed_state_bytes() > kHardCapBytes);
    CHECK(8192 * real.chunk_data_bytes() + s.saved_windows * real.fixed_state_bytes() +
          (N + turns.size() * kChunkTokens) * sizeof(int32_t) + (64ull << 20) < kHardCapBytes);
    RestoreRequirements req;
    req.require_dspark_seed = true;
    req.max_replay_tokens = 1;
    for (uint32_t turn : turns) {
        pos = turn;
        written = 0;
        RestorePlan p;
        CHECK(cache.restore(ids.data(), turn + 1, io, nullptr, &p, &why, req));
        CHECK(p.anchor_tokens == turn && p.net_skipped_tokens == turn && written == L.bytes_at(turn));
    }
    const auto restored = cache.stats();
    CHECK(restored.hits == turns.size() && !restored.restore_misses && cache.check_invariants());
    std::printf("1M sparse: %llu hashes, %llu fixed captures, %llu resident bytes, %llu/%zu exact turn hits\n",
                (unsigned long long)s.save_hashes, (unsigned long long)s.saved_windows,
                (unsigned long long)s.logical_bytes, (unsigned long long)restored.hits, turns.size());
}

void test_save_cursor_lineage() {
    Layout L{{{RegionKind::Cmp, 0, 1, 1, 0, 512}, {RegionKind::Window, 0, 1, 1, 128, 128}}};
    FakeState state(L);
    auto io = state.io();
    PrefixCache c(L, kGiB);
    auto a = make_prompt(512, 7), b = a;
    b[0] ^= 1;  // all later chunks identical; a last-chunk check would be insufficient
    SaveCursor ca(a), cb(b);
    const auto save = [&](const Ids& t, uint32_t start, SaveCursor* cur) {
        return c.save_chunk(t.data(), t.size(), start, io, false, nullptr, 0, cur);
    };
    CHECK(save(a, 0, &ca) && save(a, 128, &ca));
    CHECK(!save(b, 256, &ca));  // unrelated buffer, no cached parent
    CHECK(save(b, 0, &cb) && save(b, 128, &cb));
    CHECK(save(a, 256, &ca) && c.match(b.data(), 512).tokens == 256);
    CHECK(save(b, 256, &cb) && c.stats().nodes == 6);
    CHECK(!save(a, 385, &ca));
    c.clear();
    CHECK(!save(a, 384, &ca));  // stale ID after clear
    CHECK(c.save_committed(a.data(), 384, io, 0, nullptr, true, &ca));
    CHECK(save(a, 384, &ca) && c.match(b.data(), 512).tokens == 0);
    SaveCursor replay(a);
    const auto before = c.stats().save_hashes;
    for (uint32_t off = 0; off < 512; off += 128) CHECK(save(a, off, &replay));
    CHECK(c.stats().save_hashes == before + 4 && c.check_invariants());
    // Stateless API must not trust a reused address on a new mutable request.
    auto mutable_ids = a;
    CHECK(save(mutable_ids, 128, nullptr));
    mutable_ids[0] ^= 1;
    CHECK(!save(mutable_ids, 256, nullptr));
    PrefixCache tiny(L, 2 * (128 * sizeof(int32_t) + L.chunk_data_bytes()));
    CHECK(tiny.save_chunk(a.data(), 512, 0, io, false, nullptr, 0, &ca));
    CHECK(tiny.save_chunk(b.data(), 512, 0, io, false, nullptr, 0, &cb));
    CHECK(tiny.save_chunk(b.data(), 512, 128, io, false, nullptr, 0, &cb));
    CHECK(!tiny.save_chunk(a.data(), 512, 128, io, false, nullptr, 0, &ca));
    CHECK(tiny.check_invariants() && tiny.stats().evicted_chunks == 1);
}

void test_sparse_cone_rings() {
    using namespace vegajet::prefill;
    Ids ids(8521, 73);
    ids[2900] = kAssistant;
    ids[4101] = kUser;
    const auto L = chat_layout(ids.size());
    PrefixCache cache(L, kGiB);
    FakeState s(L);
    auto io = s.io();
    std::string why;
    uint32_t pos = 0;
    SaveCursor cursor(ids);
    const Ids anchors{2901, 4096, 4101, 8192, 8521};
    for (uint32_t expected : anchors) {
        const uint32_t end = ds41_cone_end(ids.data(), ids.size(), pos, 4096);
        CHECK(end == expected);
        while (pos < end) {
            const auto c = ds41_ced_chunk(end - pos, 193, true);
            CHECK(c.tokens && pos + c.tokens <= end);
            advance(L, s, ids, pos, pos + c.tokens, c.layers);
            pos += c.tokens;
            if (pos == end) CHECK(c.layers == 40);
        }
        check_cold(L, s, ids, pos);
        CHECK(cache.save_committed(ids.data(), pos, io, kAnchorDsparkSeeded, &why, true, &cursor));
        CHECK(cache.check_invariants());
    }
    CHECK(cache.stats().save_hashes == ids.size() / kChunkTokens);
    CHECK(cache.stats().win_bytes == anchors.size() * L.anchor_state_bytes());
    for (uint32_t end : anchors) {
        expect_hit(cache, s, Ids(ids.begin(), ids.begin() + end), end);
        // Negative control: a stale DSpark slot must differ from the cold oracle.
        FakeState cold(L);
        advance(L, cold, ids, 0, end);
        s.reg[40][0] ^= 1;
        CHECK(cold.reg != s.reg);
    }
    // Trie rows match through each requested prefix, but only complete anchors can resume.
    RestorePlan p;
    CHECK(cache.restore(ids.data(), 2816, io, nullptr, &p, &why));
    CHECK(p.matched_tokens == 2816 && p.anchor_tokens == 0);
    s.zero();
    CHECK(cache.restore(ids.data(), 8064, io, nullptr, &p, &why));
    CHECK(p.matched_tokens == 8064 && p.anchor_tokens == 4101);
    check_cold(L, s, ids, 4101);
    std::printf("[CED] five sparse anchors: cold parity for 40 rings + DSpark, no partial anchors\n");
}

// Use the actual DSML template. Tool results do not advance last_user, but a
// subsequent user message rewrites the whole assistant/tool reasoning chain.
void test_tool_turns() {
    vegajet::bpe::Vocab vocab;
    vocab.tokens = {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>",
                    "<｜System｜>", "<think>", "</think>", "｜DSML｜"};
    vocab.bos = 0; vocab.eos = 1; vocab.add_bos = true;
    vocab.types = {3, 3, 4, 4, 4, 4, 4, 4};
    for (char c = '!'; c <= '~'; ++c) vocab.tokens.emplace_back(1, c);
    vocab.tokens.insert(vocab.tokens.end(), {"Ġ", "Ċ"});
    vocab.types.resize(vocab.tokens.size(), 1);
    vegajet::bpe::Tokenizer tok;
    std::string err;
    CHECK(tok.load(std::move(vocab), &err));
    vegajet::serve::GenerateRequest req;
    req.messages = {{"user", "Read files"}};
    req.tools.tools.push_back({"read", R"({"function":{"name":"read"}})"});
    const auto encode = [&] {
        auto ids = vegajet::ds41chat::tokenize(tok, req, true);
        // Map the tiny fixture's marker ids to the official cache ABI.
        constexpr int32_t markers[] = {0, kEos, kUser, kAssistant, kSystem, kThink, kEndThink};
        for (auto& id : ids) if (uint32_t(id) < 7) id = markers[id];
        return ids;
    };
    Layout L = chat_layout(4096);
    PrefixCache cache(L, kGiB);
    FakeState s(L);
    auto io = s.io();
    auto prompt = encode();
    const uint32_t first = prompt.size() - 1;
    uint32_t resume = 0;
    for (int i = 0; i < 3; ++i) {
        const uint32_t header = prompt.size() - 1;
        CHECK(prompt.back() == kThink && turn_boundary(prompt.data(), prompt.size(), header));
        advance(L, s, prompt, resume, header);
        CHECK(cache.save_committed(prompt.data(), header, io, kAnchorDsparkSeeded, &err, true));
        req.messages.push_back({"assistant", "", "inspect", {{"id", "read", R"({"file":"a"})"}}});
        req.messages.push_back({"tool", std::string(200, 'a' + i), "", {}, "id"});
        auto retained = encode();
        const auto eos = std::find(retained.begin() + header, retained.end(), kEos);
        CHECK(eos != retained.end());
        const uint32_t end = uint32_t(eos - retained.begin()) + 1;
        advance(L, s, retained, header, end);
        CHECK(cache.save_committed(retained.data(), end, io, kAnchorDsparkSeeded, &err, true));
        expect_hit(cache, s, retained, end);
        req.messages[req.messages.size() - 2].reasoning_content.clear();
        prompt = encode();
        CHECK(prompt[header] == kThink && prompt[header + 1] == kEndThink);
        expect_hit(cache, s, prompt, header);
        resume = header;
    }
    req.messages.push_back({"user", "Continue"});
    const auto next = encode();
    CHECK(next[first] == kEndThink);
    expect_hit(cache, s, next, first);
    CHECK(cache.check_invariants());
}

void test_thinking_turns() {
    const auto L = chat_layout();
    PrefixCache cache(L, 20 * kGiB);
    CHECK(cache.capacity_bytes() == 12 * kGiB);
    FakeState s(L);
    auto io = s.io();
    uint64_t row_reads = 0;
    const auto read = io.read;
    io.read = [&](size_t ri, uint64_t off, uint8_t* dst, size_t bytes, std::string* err) {
        const auto kind = L.regions[ri].kind;
        if (kind == RegionKind::Cmp || kind == RegionKind::Ikey) row_reads += bytes;
        return read(ri, off, dst, bytes, err);
    };
    std::string why;
    Ids history{0, kSystem, 30, 31, 32, 33, 34};
    const uint32_t system = uint32_t(history.size());
    uint32_t reuse = 0;
    Ids first_request, first_answer;
    for (int turn = 1; turn <= 3; ++turn) {
        history.push_back(kUser);
        history.insert(history.end(), turn == 1 ? 262 : 5, 400 + turn);
        history.push_back(kAssistant);
        const uint32_t header = uint32_t(history.size());
        Ids request = history;
        request.push_back(kThink);
        if (turn == 1) first_request = request;
        expect_hit(cache, s, request, reuse);
        const uint32_t n = uint32_t(request.size());
        for (uint32_t pos = reuse; pos < n;) {
            const uint32_t m = uint32_t(prefill_span(request.data(), n, pos, 93));
            CHECK(m && pos + m <= n);
            advance(L, s, request, pos, pos + m);
            pos += m;
            if (pos % kChunkTokens == 0)
                CHECK(cache.save_chunk(request.data(), n, pos - kChunkTokens, io, true, &why, kAnchorDsparkSeeded));
            else if (turn_boundary(request.data(), n, pos))
                CHECK(cache.save_committed(request.data(), pos, io, kAnchorDsparkSeeded, &why, true));
            CHECK(cache.check_invariants() && cache.bytes_used() <= kHardCapBytes);
        }
        check_cold(L, s, request, n);
        if (turn == 1) {
            // Two complete chunks once, plus the own tail rows of each partial turn (four save points in all).
            CHECK(cache.stats().data_bytes >= L.tail_rows_bytes(0, header) && cache.stats().data_bytes <= L.tail_rows_bytes(0, header) + 4 * L.chunk_data_bytes());
            CHECK(cache.stats().win_bytes == 4 * L.anchor_state_bytes());
        }
        // Stop-terminated generation. The second long thought promotes the shared partial into a full
        // child. All earlier anchors in this chunk must remain independently addressable afterwards.
        Ids generated = request;
        generated.insert(generated.end(), turn == 2 ? 150 : 7, 800 + turn);
        const Ids answer{kEndThink, 900 + turn, 1000 + turn, kEos};
        generated.insert(generated.end(), answer.begin(), answer.end());
        advance(L, s, generated, n, uint32_t(generated.size()));
        CHECK(cache.save_committed(generated.data(), uint32_t(generated.size()), io, kAnchorDsparkSeeded, &why, true));
        if (turn == 1) {
            first_answer = generated;
            CHECK(cache.stats().data_bytes >= L.tail_rows_bytes(0, uint32_t(generated.size())) &&
                  cache.stats().data_bytes <= L.tail_rows_bytes(0, uint32_t(generated.size())) + 5 * L.chunk_data_bytes());
            CHECK(cache.stats().win_bytes == 5 * L.anchor_state_bytes());
        }
        history.insert(history.end(), answer.begin(), answer.end());  // header now followed by </think>, not <think>
        const auto mismatch = std::mismatch(history.begin(), history.end(), generated.begin(), generated.end());
        CHECK(uint32_t(mismatch.first - history.begin()) == header);
        std::printf("thinking turn %d: hit=%u suffix=%u pre-think=%u cold state exact\n", turn, reuse, n - reuse, header);
        reuse = header;
    }
    // Alternate same-chunk branches: retain thinking (tools), edit the first user, or edit the system.
    first_answer.push_back(kUser);
    expect_hit(cache, s, first_answer, uint32_t(first_answer.size() - 1));
    expect_hit(cache, s, first_request, uint32_t(first_request.size() - 1));
    first_request[system + 1] ^= 1;
    expect_hit(cache, s, first_request, system);
    first_request[2] ^= 1;
    expect_hit(cache, s, first_request, 0);
    const Ids tools{0, kSystem, kThink, 72, kEndThink, kUser, 73, kAssistant, kThink};
    CHECK(prefill_span(tools.data(), tools.size(), 0, 128) == 5);
    CHECK(prefill_span(tools.data(), tools.size(), 5, 128) == 3);
    CHECK(cache.check_invariants());
    cache.clear();
    CHECK(cache.check_invariants() && cache.bytes_used() == 0);
}

void test_mtp_stop_lineage() {
    const auto L = chat_layout();
    const Ids stops{65, 66};
    for (int32_t stop : {kEos, 66, 12}) {
        PrefixCache c(L, kHardCapBytes);
        FakeState s(L);
        auto io = s.io();
        std::string why;
        Ids seq = make_prompt(127, 123);  // root already appended, then cross the chunk boundary
        const Ids block{77, stop, 78, 79, kEos};
        vegajet::sampling::CommittedLoopGuard guard;
        auto decode = [](int32_t id) { return std::to_string(id == 77 ? 11 : id) + ", "; };
        for (int i = 1; i <= 10; ++i) CHECK(!guard.masked.append(decode(i)));
        const size_t keep = guard.clip(block.data(), committed_count(block.data(), block.size(), kEos, stops), decode);
        CHECK(keep == 2 && committed_count(block.data(), 1, kEos, stops) == 1);
        if (stop != 12) CHECK(committed_count(block.data() + 1, 3, kEos, stops) == 1);
        Ids discarded = seq;
        discarded.insert(discarded.end(), block.begin(), block.end());
        Ids streamed;
        for (size_t i = 0; i < keep; ++i) {
            if (record_accepted(&seq, block[i], kEos, stops)) break;
            streamed.push_back(block[i]);
            guard.detected = guard.masked.append(decode(block[i]));
            if (guard.detected) break;
        }
        CHECK(guard.detected == (stop == 12));
        CHECK(seq.size() == 127 + keep && seq.back() == stop && streamed.front() == 77);
        CHECK(streamed.size() == (stop == 12 ? 2u : 1u));
        // Model the undo slot at root + keep. Later proposals overwrote the wrapped rings and
        // pool; their append-only rows remain physically present but must NEVER be serialized.
        advance(L, s, discarded, 0, uint32_t(seq.size()));
        const FakeState committed = s;
        advance(L, s, discarded, uint32_t(seq.size()), uint32_t(discarded.size()));
        CHECK(committed.reg[0] != s.reg[0] && committed.reg.back() != s.reg.back());
        for (size_t j = 0; j < L.regions.size(); ++j) {
            const auto kind = L.regions[j].kind;
            if (kind != RegionKind::Cmp && kind != RegionKind::Ikey) s.reg[j] = committed.reg[j];
        }
        CHECK(c.save_committed(seq.data(), uint32_t(seq.size()), io, kAnchorDsparkSeeded, &why, true));
        CHECK(c.stats().data_bytes == L.tail_rows_bytes(0, 129));
        expect_hit(c, s, discarded, 129);
        discarded[129] ^= 1;
        expect_hit(c, s, discarded, 129);
        discarded[128] ^= 1;
        RestorePlan p;
        CHECK(c.restore(discarded.data(), uint32_t(discarded.size()), io, nullptr, &p, &why));
        CHECK(p.anchor_tokens == 0 && c.check_invariants());
    }
    std::printf("MTP lineage: accepted stop included, trailing drafts excluded (EOS + custom stop + loop)\n");
}

void test_short_turn_pressure() {
    const auto L = chat_layout();
    PrefixCache c(L, 2 * L.anchor_state_bytes() + L.chunk_data_bytes());
    FakeState s(L);
    auto io = s.io();
    std::string why;
    Ids a{0, kSystem, 71, kUser, 1, kAssistant}, b = a, d = a;
    b[4] = 2;
    d[4] = 3;
    for (const auto* ids : {&a, &b, &d}) {
        s.zero();
        advance(L, s, *ids, 0, 6);
        CHECK(c.save_committed(ids->data(), 6, io, kAnchorDsparkSeeded, &why, true));
        CHECK(c.check_invariants() && c.bytes_used() <= c.capacity_bytes());
    }
    expect_hit(c, s, a, 0);
    expect_hit(c, s, b, 6);
    expect_hit(c, s, d, 6);
    CHECK(c.stats().evicted_win == 1);
    c.clear();
    CHECK(c.check_invariants() && c.bytes_used() == 0);

    // Exactly enough space for two snapshots, each with its own rows.
    const uint64_t cap = 2 * L.anchor_state_bytes() + L.tail_rows_bytes(0, 33) + L.tail_rows_bytes(0, 49) + (33 + 49) * sizeof(int32_t);
    PrefixCache tight(L, cap);
    const auto nested = make_prompt(49, 80);
    s.zero();
    advance(L, s, nested, 0, 33);
    CHECK(tight.save_committed(nested.data(), 33, io, kAnchorDsparkSeeded, &why, true));
    advance(L, s, nested, 33, 49);
    CHECK(tight.save_committed(nested.data(), 49, io, kAnchorDsparkSeeded, &why, true));
    CHECK(tight.bytes_used() == cap && tight.check_invariants() && !tight.stats().evicted_win);
    auto branch = nested;
    branch[33] ^= 1;
    expect_hit(tight, s, branch, 33);
    expect_hit(tight, s, nested, 49);
}
}  // namespace

int main() {
    test_layout_and_cap();
    test_hash_matching_and_branches();
    test_save_restore_byte_integrity();
    test_lru_eviction_under_cap();
    test_protected_lru();
    test_nvme_spill();
    test_single_copy_guard();
    test_67584_window_region_staging_and_parity();
    test_sparse_million();
    test_save_cursor_lineage();
    test_sparse_cone_rings();
    test_thinking_turns();
    test_tool_turns();
    test_mtp_stop_lineage();
    test_short_turn_pressure();
    if (fails) {
        std::printf("test_prefix_cache_12g: %d FAILED\n", fails);
        return 1;
    }
    std::printf("test_prefix_cache_12g: OK (hash match, 12 GiB cap/LRU, exact save/restore, NVMe spill)\n");
    return 0;
}
