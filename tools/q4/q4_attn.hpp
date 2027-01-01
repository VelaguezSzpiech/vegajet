// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/q4/q4_abi_attn.hpp"
#include "ops/kernels/q4/q4_abi_check.hpp"
#include "tools/q4/q4_scan.hpp"
#include <memory>
#include <set>
#include <cstdlib>
#include <cstddef>

namespace vegajet::q4 {
// Diagnostic only. Read one complete sparse decode batch at normal shutdown;
// avoid synchronizing inside a recorded step. Lists are sorted by selection.
struct IndexSample {
    IndexState* state = nullptr;
    uint32_t* lists = nullptr;
    uint32_t layers = 0, pinned = 0;
    ~IndexSample() {
        if (!lists) return;
        auto row = [&](uint32_t l, uint32_t m) { return lists + (l*kMaxBatch+m)*kIdxMaxBlocks; };
        auto valid = [&](uint32_t m) { return (state->scan[m]+1)/4 > kIdxMaxBlocks; };
        for (uint32_t b = 0; b < layers; ++b) {
            for (uint32_t a = 0; a < b; ++a) {
                uint32_t hits = 0, total = 0;
                for (uint32_t m = 0; m < kMaxBatch; ++m) if (valid(m)) {
                    const auto src = row(a,m);
                    for (uint32_t i = 0; i < kIdxMaxBlocks; ++i)
                        hits += std::binary_search(src, src+kIdxMaxBlocks, row(b,m)[i]);
                    total += kIdxMaxBlocks;
                }
                if (total) std::fprintf(stderr,"INDEX_PAIR %u:%u hits=%u total=%u\n", b,a,hits,total);
            }
            std::set<uint32_t> blocks;
            uint32_t reads = 0, total = 0;
            for (uint32_t m = 0; m < kMaxBatch; ++m) if (valid(m)) {
                for (uint32_t i = 0; i < kIdxMaxBlocks; ++i) {
                    const uint32_t x = row(b,m)[i];
                    if (x < pinned/4) { ++reads; blocks.insert(x); }
                }
                total += kIdxMaxBlocks;
            }
            if (total) std::fprintf(stderr,"INDEX_PREFIX layer=%u pinned_tokens=%u reads=%u unique=%zu total=%u\n",b,pinned,reads,blocks.size(),total);
        }
    }
};

// The plain single-token path can store the base SSM plus at most three
// exact rank-one updates. Verify's own pending banks are never reused here.
struct GdnPolicy {
    vjhsa::Kernel deferred, drain, fast;
    // VJ_Q4_GDN_CHECK, loaded if set at startup: one launch for the linear
    // attention of a drafted check. "1" writes the matrix on every check, "2"
    // shares the records of the plain path (needs VJ_Q4_GDN_DEFER=1).
    vjhsa::Kernel check, check_drain;
    // VJ_Q4_GDN_HALF (lossy), loaded if set at startup, 1 = on: 16-bit matrices from 17 plain rows on.
    vjhsa::Kernel half, half_back, half_check;
    uint64_t cells = 0;
    uint64_t table = 0, records = 0;
    uint32_t layers = 0, heads = 0, slots = 0, dirty = 0;
    std::vector<uint8_t> possible;

    // Card memory init() will take.
    static uint64_t bytes(size_t layers, uint32_t heads, uint32_t slots) {
        if (!std::getenv("VJ_Q4_GDN_DEFER")) return 0;
        return uint64_t(layers) * slots * heads * (kGdnLength * sizeof(float) + (std::getenv("VJ_Q4_GDN_HALF") ? 32768u : 0u));
    }
    template<class Cache>
    void init(vjhsa::Queue& q, const Cache& lin, uint32_t width, uint32_t capacity) {
        std::map<std::string,hsa_executable_t> modules;
        if (std::getenv("VJ_Q4_GDN_CHECK") && !lin.empty()) {
            const char* file = std::getenv("VJ_Q4_GDN_CHECK_CO");
            check = q.load(file ? file : "vj_q4_gdn_check.co", "vj_q4_gdn_check", modules);
            check_drain = q.load(file ? file : "vj_q4_gdn_check.co", "vj_q4_check_drain", modules);
        }
        if (!std::getenv("VJ_Q4_GDN_DEFER") || lin.empty()) return;
        const char* path = std::getenv("VJ_Q4_ATTN_CO");
        auto load = [&](const char* name) { return q.load(path ? path : "vj_q4_attn.co", name, modules); };
        deferred = load("vj_q4_gdn_defer");
        if (std::getenv("VJ_Q4_GDN_FAST")) fast = load("vj_q4_gdn_fast");
        drain = load("vj_q4_state_drain");
        layers = uint32_t(lin.size()); heads = width; slots = capacity;
        possible.assign(slots, 0);
        records = uint64_t(q.alloc(size_t(layers) * slots * heads * kGdnLength * sizeof(float)));
        auto* pointers = static_cast<uint64_t*>(q.alloc_uncached(layers * sizeof(uint64_t)));
        for (uint32_t l = 0; l < layers; ++l) pointers[l] = lin[l].ssm;
        table = uint64_t(pointers);
        if (std::getenv("VJ_Q4_GDN_HALF")) {
            const char* file = std::getenv("VJ_Q4_GDN_HALF_CO");
            half = q.load(file ? file : "vj_q4_gdn_half.co", "vj_q4_gdn_half", modules);
            if (const char* late = std::getenv("VJ_Q4_CHECK_HALF_CO")) half_check = q.load(late, "vj_q4_check_half", modules);
            half_back = q.load(file ? file : "vj_q4_gdn_half.co", "vj_q4_half_back", modules);
            cells = uint64_t(q.alloc(size_t(layers) * slots * heads * 32768u));
        }
    }
    uint64_t at(uint32_t l, uint32_t sid) const {
        return records + (uint64_t(l) * slots + sid) * heads * kGdnLength * sizeof(float);
    }
    // Prefix snapshots are saved only in single-chat prefill (materialized).
    // Clear the old records even on restores at exactly the same position.
    void discard(uint32_t sid) {
        // Not only when `possible` is set: a plan recorded before the last discard can still have written records for this slot.
        if (!records || sid >= slots) return;
        for (uint32_t l = 0; l < layers; ++l)
            vjhsa::check(hsa_amd_memory_fill(reinterpret_cast<void*>(at(l, sid)), 0, heads * kGdnLength), "clear deferred state");
        if (possible[sid]) possible[sid] = 0, --dirty;
    }
    // Look-ahead recording doesn't know the next sequence IDs. The
    // hint can overestimate, but only execution sets a valid tag.
    void mark(uint32_t layer) {
        if (layer || dirty == slots) return;
        std::fill(possible.begin(), possible.end(), 1);
        dirty = slots;
    }
    // True: the whole linear attention of this layer is recorded.
    bool issue(vjhsa::Queue& q, const LinAttnStepKA& a, uint32_t layer, bool plain) {
        const char* mode = std::getenv("VJ_Q4_GDN_DEFER");
        const char* one = check.object && a.verify_mode ? std::getenv("VJ_Q4_GDN_CHECK") : nullptr;
        if (one && (!std::strcmp(one, "1") || !std::strcmp(one, "2")) && a.M > 8u && a.n_seqs >= 4u &&
            a.M <= 3u * a.n_seqs &&  // a group runs all rows of its chat: from four each, the many small groups are as fast
            a.conv_snap && a.v_heads == 2u * a.qk_heads) {
            const bool keep = *one == '2' && records && mode && !std::strcmp(mode, "1");
            const char* small = keep && half_check.object ? std::getenv("VJ_Q4_GDN_HALF") : nullptr;
            if (small && !std::strcmp(small, "1")) {
                mark(layer);
                q.dispatch(half_check, GdnCheckHalfKA{a, at(layer, 0), cells + uint64_t(layer) * slots * heads * 32768u}, true, a.qk_heads, a.n_seqs, 1, 1024);
                return true;
            }
            if (keep) back(q, a, layer), mark(layer);
            else materialize(q, a, layer);
            GdnCheckKA ka{a, keep ? at(layer, 0) : 0};
            q.dispatch(check, ka, true, a.qk_heads, a.n_seqs, 1, 1024);
            return true;
        }
        if (!records) return false;
        if (plain && a.M >= 9u && a.M <= kMaxBatch && mode && !std::strcmp(mode, "1")) {
            mark(layer);
            GdnReplayKA ka{a, at(layer, 0)};
            const char* small = half.object && (a.M >= 17u || half_check.object) ? std::getenv("VJ_Q4_GDN_HALF") : nullptr;
            if (small && !std::strcmp(small, "1")) {
                const GdnHalfKA h{a, at(layer, 0), cells + uint64_t(layer) * slots * heads * 32768u};
                q.dispatch(half, h, true, heads, a.n_seqs, 1, 1024);
                return true;
            }
            back(q, a, layer);
            const char* schedule = fast.object ? std::getenv("VJ_Q4_GDN_FAST") : nullptr;
            const bool use_fast = schedule && !std::strcmp(schedule, "1");
            q.dispatch(use_fast ? fast : deferred, ka, true, heads, a.n_seqs, 1, 1024);
            return true;
        }
        materialize(q, a, layer);
        return false;
    }
    void back(vjhsa::Queue& q, const LinAttnStepKA& a, uint32_t layer) {  // one packet for all layers
        if (!cells || layer || !dirty) return;
        q.dispatch(half_back, GdnHalfBackKA{{table, records, a.seq_ids, a.seq_starts, a.positions, heads, slots}, cells}, true, (heads + 3u) / 4u, a.n_seqs, layers, 256);
    }
    void materialize(vjhsa::Queue& q, const LinAttnStepKA& a, uint32_t layer) {
        if (!records || layer || !dirty) return;
        back(q, a, layer);
        const GdnFlushKA flush{table, records, a.seq_ids, a.seq_starts, a.positions, heads, slots};
        if (check_drain.object) {  // after a check the tag lies pend_n positions back
            const GdnCheckFlushKA late{flush, a.pend_n};
            q.dispatch(check_drain, late, true, (heads + 3u) / 4u, a.n_seqs, layers, 256);
        } else q.dispatch(drain, flush, true, (heads + 3u) / 4u, a.n_seqs, layers, 256);
    }
};

struct IndexCache {
    static constexpr uint32_t layers = 10;
    static constexpr size_t list_bytes = kMaxBatch*kIdxMaxBlocks*sizeof(uint32_t);
    IndexState* state = nullptr;
    uint64_t lists = 0;
    uint32_t source[layers]{};
    bool stride = false;
    std::shared_ptr<IndexSample> sample;
    vjhsa::Kernel plan, copy, scores, weights, values, plane, fixed_values, scores_four;
    vjhsa::Kernel index_dpp, values_lane, full_pipe;
    static bool enabled(const vjhsa::Kernel& kernel, const char* name) {
        const char* value = kernel.object ? std::getenv(name) : nullptr;
        return value && !std::strcmp(value, "1");
    }
    vjhsa::Kernel local_project, other_select;
    // Change handles only at a plan boundary (the benchmark discards the
    // look-ahead plan before toggling). Both local and split scans use wide.
    bool cut_active = false;
    void choose_select(vjhsa::Kernel& wide) {
        if (!other_select.object) return;
        const char* s = std::getenv("VJ_Q4_SELECT_CUT");
        const bool on = s && !std::strcmp(s, "1");
        if (on != cut_active) {
            std::swap(wide, other_select);
            cut_active = on;
        }
    }
    template<class Rank, class Layer>
    bool project(Rank& R, const Layer& L, uint32_t card, uint32_t M) {
        if (!local_project.object || M < 9 || M > kMaxBatch ||
            L.idx_q.fmt != kWFmtBF16 || L.idx_k.fmt != kWFmtBF16 ||
            L.idx_q.cols != 2048 || L.idx_k.cols != 2048 || L.idx_q.rows != 512 || L.idx_k.rows != 128) return false;
        const char* s = std::getenv("VJ_Q4_INDEX_LOCAL");
        if (!s || std::strcmp(s, "1")) return false;
        const auto my = scan_rows(card, M);
        IndexProjectKA args{L.idx_q.wq, L.idx_k.wq, R.mixed, R.idx_qk, M, my.first, my.count, 0};
        const uint32_t groups = ((M + 3u) / 4u) * 16u + ((my.count + 3u) / 4u) * 64u;
        R.q.dispatch(local_project, args, false, groups, 1, 1, 256);
        return true;
    }
    static bool aligned(const FullAttnKA& a) {
        return a.q_heads == 8 && a.kv_n == 1 && a.q_head0 == 8u * a.kv0;
    }
    bool use_fixed(const FullAttnKA& a) const {
        if (!fixed_values.object || !aligned(a)) return false;
        const char* s = std::getenv("VJ_Q4_VALUES_FIXED");
        return s && !std::strcmp(s, "1");
    }
    bool use_four(const FullAttnKA& a) const {
        if (!scores_four.object || !aligned(a)) return false;
        const char* s = std::getenv("VJ_Q4_SCORES_FOUR");
        return s && !std::strcmp(s, "1");
    }
    void init(vjhsa::Queue& q, bool packed, uint32_t n, uint32_t budget) {
        const char* s = std::getenv("VJ_Q4_INDEX_STRIDE");
        const char* share = std::getenv("VJ_Q4_INDEX_SHARE");
        const bool measure = std::getenv("VJ_Q4_INDEX_MEASURE");
        const char* path = std::getenv("VJ_Q4_ATTN_CO");
        std::map<std::string,hsa_executable_t> modules;
        auto load = [&](const char* name) { return q.load(path ? path : "vj_q4_attn.co",name,modules); };
        if (packed && std::getenv("VJ_Q4_INDEX_PLANE")) plane = load(VJ_Q4_QSA_NAME(vj_q4_index_plane));
        // Preload with 0 for an in-process A/B, enable with 1.
        if (packed && std::getenv("VJ_Q4_INDEX_DPP")) index_dpp = load(VJ_Q4_QSA_NAME(vj_q4_index_dpp));
        if (packed && std::getenv("VJ_Q4_VALUES_LANE")) values_lane = load("vj_q4_values_lane");
        if (packed && std::getenv("VJ_Q4_FULL_PIPE")) full_pipe = load("vj_q4_full_pipe");
        if (packed && std::getenv("VJ_Q4_VALUES_FIXED")) fixed_values = load("vj_q4_fixed_values");
        if (packed && std::getenv("VJ_Q4_SCORES_FOUR")) scores_four = load("vj_q4_scores_four");
        if (packed && std::getenv("VJ_Q4_SELECT_CUT")) other_select = load(VJ_Q4_QSA_NAME(vj_q4_select_cut));
        if (packed && std::getenv("VJ_Q4_INDEX_LOCAL")) local_project = load("vj_q4_local_project");
        if (!s && !share && !measure) return;
        if (!packed || budget != kIdxBudget || n != layers) vjhsa::die("index reuse needs packed, 2048 budget, ten full layers");
        if (s && std::strcmp(s,"2")) vjhsa::die("VJ_Q4_INDEX_STRIDE must be 2");
        stride = s != nullptr;
        if (measure && (s || share)) vjhsa::die("measure independent selections without reuse");
        if (measure && q.dev != 0) return;
        for (uint32_t i=0; i<n; ++i) source[i]=i;
        if (share) for (;;) {
            unsigned b,a; int used=0;
            if (std::sscanf(share,"%u:%u%n",&b,&a,&used)!=2 || b>=n || a>=b || source[b]!=b)
                vjhsa::die("VJ_Q4_INDEX_SHARE expects target:earlier,... (zero based)");
            source[b]=a;
            share += used;
            if (!*share) break;
            if (*share++ != ',') vjhsa::die("bad index pair delimiter");
        }
        plan = load("vj_q4_index_plan");
        if (share) copy = load("vj_q4_index_copy");
        if (stride) {
            scores = load("vj_q4_reuse_scores_packed");
            weights = load("vj_q4_reuse_attn_weights");
            values = load("vj_q4_reuse_values_packed");
        }
        state = static_cast<IndexState*>(q.alloc_uncached(sizeof(IndexState)));
        std::memset(state,0,sizeof(IndexState));
        lists = uint64_t(measure ? q.sys->host_alloc(n*list_bytes) : q.alloc(n*list_bytes));
        if (measure) {
            sample = std::make_shared<IndexSample>();
            sample->lists = reinterpret_cast<uint32_t*>(lists);
            sample->layers = n; sample->state = state;
        }
    }
    void invalidate() {
        if (state) state->invalidate();
    }
    // Draft and non-decode steps clear continuity, even if they are dense.
    bool prepare(vjhsa::Queue& q, AttnSplitKA& ka, uint32_t layer, bool decode) {
        auto& a = ka.attn;
        decode = decode && a.M <= kMaxBatch; // never mask a wider verify/prefill batch
        if (!layer) {
            IndexPlanKA p{uint64_t(state),a.positions,a.seq_ids,a.M,a.idx_budget,stride,decode};
            q.dispatch(plan,p,true,1,1,1,64);
        }
        if (!decode) return false;
        a.top_blocks = lists + layer*list_bytes;
        const bool borrow = source[layer]!=layer;
        a.positions = uint64_t(borrow ? state->borrow : state->scan);
        if (borrow) {
            IndexCopyKA c{a.positions,lists+source[layer]*list_bytes,a.top_blocks,kIdxMaxBlocks,0};
            q.dispatch(copy,c,true,a.M,1,1,256);
        }
        return stride;
    }
};
}
