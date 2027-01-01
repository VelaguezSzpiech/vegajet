import re
def sub(p,L):
    s=open(p).read()
    for a,b,*n in L:
        n=n[0] if n else 1
        assert s.count(a)==n,(p,s.count(a),a[:160]); s=s.replace(a,b)
    open(p,'w').write(s)
# ---- buffers
sub('core/hy41_step.hpp',[
('inline StepBuffers alloc_step(const Alloc& get, uint32_t context, uint32_t layers = kLayers, bool striped = false) {\n    if (context > kMaxContext || (context > kMirrored && !striped)','// far: positions from 2048 on live in the packed cache (core/hy41_far.hpp); the fp16 tiles end behind the rows a draft block can reach from there.\ninline StepBuffers alloc_step(const Alloc& get, uint32_t context, uint32_t layers = kLayers, bool striped = false, bool far = false) {\n    if (context > kMaxContext || (context > kMirrored && !striped && !far)'),
('const bool large = context > kMirrored;','const bool large = context > kMirrored && !far;'),
('const uint32_t tiles = large ? key_row','const uint32_t tiles = large || far ? key_row'),
('get("sparse", uint64_t(tiles) * kPool * kCacheRowBytes)','get("sparse", uint64_t(far ? kTopPools + 3u : tiles) * kPool * kCacheRowBytes)'),
('if (large) b.screen[l]','if (large || far) b.screen[l]'),
('large ? kMirroredPools : tiles)','large ? kMirroredPools : far ? kTopPools : tiles)')])
# ---- far kernels: the number of records goes with the gather
sub('core/hy41_far.hpp',[('struct GatherKA { uint64_t home, packed, sel, region; uint32_t format, pad; };','struct GatherKA { uint64_t home, packed, sel, region; uint32_t format, pools; };             // pools: records of the packed cache')])
sub('core/hy41_far_step.hpp',[('f.region[l], f.format, 0}','f.region[l], f.format, pools(f.context)}'),
('inline bool is_far_list','''// Every place the launches read or write. have(va, bytes). False: not one of them, or a wrong grid or number.
template <class Have> inline bool spans(const Launch& x, Have have) {
    const auto is = [&](const char* k) { return !std::strcmp(x.kernel, k); };
    if (x.gy != 1u || x.block != 256u) return false;
    if (is("vj_hy41_far_pack")) {
        PackKA a; if (x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a);
        if (x.gx != 2u || !is_far(a.pos) || a.pos + a.rows > kMaxContext || !a.rows || a.row + a.rows > kRowsMax || a.format > kFar6 || a.pos < a.row + kTopPositions) return false;
        const uint32_t p0 = a.pos / kPool, p1 = (a.pos + a.rows - 1u) / kPool;
        return have(a.stage, kStageBytes), have(a.packed + uint64_t(p0 - kFirstPool) * record(a.format), uint64_t(p1 - p0 + 1u) * record(a.format)), true;
    }
    if (is("vj_hy41_far_gather")) {
        GatherKA a; if (x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a);
        if (x.gx != kGatherGroups || a.format > kFar6 || !a.pools) return false;
        return have(a.home, uint64_t(kFirstPool) * kTileBytes), have(a.packed, uint64_t(a.pools) * record(a.format)), have(a.sel, kTopPools * 4ull), have(a.region, kRegionBytes), true;
    }
    if (is("vj_hy41_far_merge")) {
        attn::IndexMergeKA a; if (x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a);
        if (x.gx != 1u || a.card >= kCards || !a.tag || a.tag > 65535u || a.own < kFirstPool || a.own >= kMaxContext / kPool || a.sel_flag) return false;
        return have(a.list, kListBytes), have(a.rx[0], kListBytes), have(a.rx[1], kListBytes), have(a.sel, (kTopPools + 2u) * 4ull), have(a.status, 4), true;
    }
    if (is("vj_hy41_stripe_query") || is("vj_hy41_stripe_scan")) {
        attn::IndexScanKA a; if (x.bytes != sizeof a) return false; std::memcpy(&a, x.ka, sizeof a);
        const uint32_t tiles = a.n > a.n0 ? a.t1 + (a.n - a.n0) : a.t0 + a.n0;
        if (x.gx != attn::kIGroups || a.card >= kCards || !a.tag || a.tag > 65535u || !a.n || a.n0 > a.n || !a.list || a.sel || a.sel_flag || a.epoch || tiles > kCacheTiles) return false;
        have(a.qa, kQRank * 4ull), have(a.qa_norm, kQRank * 4ull), have(a.w, kIdxHeads * 4ull), have(a.q_b, uint64_t(kIdxHeads) * kIdxDim * q8_stride(kQRank)), have(a.rope, kRot * 4ull);
        have(a.keys, uint64_t(tiles) * kIdxDim * 4u), have(a.screen, uint64_t(tiles) * kScreenBytes), have(a.list, kListBytes), have(a.tx[0], kListBytes), have(a.tx[1], kListBytes);
        return have(a.tmp, 4u * attn::scan_tmp(a.n)), have(a.sync, attn::kISync * 4ull), true;
    }
    return false;
}
inline bool is_far_kernel(const char* k) { return !std::strncmp(k, "vj_hy41_far_", 12) || !std::strcmp(k, "vj_hy41_stripe_query") || !std::strcmp(k, "vj_hy41_stripe_scan"); }
inline bool is_far_list''')])
sub('core/hy41_synth_guard.hpp',[
('        using S=std::string_view; S k(name);\n        if (AttnBinding::handles(k)) {','''        using S=std::string_view; S k(name);
        if (far::is_far_kernel(name)) {
            Launch x{}; x.kernel=name; x.gx=gx; x.gy=gy; x.block=block; x.bytes=bytes; std::memcpy(x.ka,ptr,bytes);
            need(far::spans(x,[&](uint64_t va,uint64_t n){span(c,va,n);return true;})); return;
        }
        if (AttnBinding::handles(k)) {'''),
('auto a=get<IndexStoreKA>(ptr,bytes); need(a.pos<kTopPositions);','auto a=get<IndexStoreKA>(ptr,bytes); need(a.pos<kMaxContext); if (a.reset_sync) mem(a.reset_sync,attn::kISync*4);')])
s=open('core/hy41_synth_guard.hpp').read()
if 'hy41_far_step.hpp' not in s:
    i=s.index('#include "core/'); s=s[:i]+'#include "core/hy41_far_step.hpp"\n'+s[i:]; open('core/hy41_synth_guard.hpp','w').write(s)
# ---- draft
sub('core/hy41_draft_engine.hpp',[
('// Positions up to 2048: there the target\'s selection is every earlier pool, so the pool list is 0, 1, 2, ...','''// Positions up to 2048: there the target's selection is every earlier pool, so the pool list is 0, 1, 2, ...
// Behind them the target leaves the 511 pools of a row and its own one side by side (core/hy41_far.hpp): the same list, on the region of the accepted row,
// with the anchor at far::near_anchor. The rotary factors are those of the true position, from a ring that refill() keeps ahead of the anchor.'''),
('uint64_t hidden[4] = {}, cache[kLayers] = {}, cache_bytes = 0, out_bytes = 0;','uint64_t hidden[4] = {}, cache[kLayers] = {}, cache_bytes = 0, out_bytes = 0; uint64_t region[4][kLayers] = {};'),
('static constexpr uint32_t kLast = 2048;             // last anchor position with the full pool list','static constexpr uint32_t kLast = 2048;             // last anchor position with the full pool list\n    static constexpr uint32_t kRing = 4096;             // positions in the table of rotary factors of a far context'),
('uint32_t context = 0, tag = 1;','uint32_t context = 0, tag = 1, positions = 0, filled = 0;      // context: rows of a cache as the draft step sees it; positions: of the model'),
('bool both = false, bool bf16 = true) {','bool both = false, bool bf16 = true, uint32_t all_positions = 0) {'),
('        context = ctx;\n','        context = ctx, positions = all_positions ? all_positions : ctx;\n'),
('put(x.rope, "rope", uint64_t(ctx) * kRot * 4u);','put(x.rope, "rope", uint64_t(table_rows()) * kRot * 4u);'),
('''        std::vector<float> t(size_t(context) * kRot);
        for (uint32_t p = 0; p < context; ++p) for (uint32_t i = 0; i < kRot / 2u; ++i) {
            const double phi = double(p) * std::pow(1e7, -double(i) / double(kRot / 2u));
            t[size_t(p) * kRot + 2u * i] = float(std::cos(phi)), t[size_t(p) * kRot + 2u * i + 1u] = float(std::sin(phi));
        }
        return t;
    }''','''        return rope_rows(0, table_rows());
    }
    static std::vector<float> rope_rows(uint32_t from, uint32_t n) {
        std::vector<float> t(size_t(n) * kRot); double inv[kRot / 2u];
        for (uint32_t i = 0; i < kRot / 2u; ++i) inv[i] = std::pow(1e7, -double(i) / double(kRot / 2u));
        for (uint32_t p = 0; p < n; ++p) for (uint32_t i = 0; i < kRot / 2u; ++i) {
            const double phi = double(from + p) * inv[i];
            t[size_t(p) * kRot + 2u * i] = float(std::cos(phi)), t[size_t(p) * kRot + 2u * i + 1u] = float(std::sin(phi));
        }
        return t;
    }
    // Far context: slot = position % kRing, and the first rows once more behind the ring, so that a block never wraps. Ring rows filled - kRing .. filled - 1 are held.
    bool ring() const { return positions > context; }
    uint32_t table_rows() const { return ring() ? kRing + kMaxDrafts : context; }
    uint32_t rope_slot(uint32_t a) const { return ring() ? a % kRing : a; }
    // On idle cards, before a round at position pos: put(card, address, floats, count) writes card memory. Half a ring at a time, seldom.
    template <class Put> bool refill(uint32_t pos, Put put) {
        if (!ring()) return true;
        const uint32_t half = kRing / 2u;
        uint32_t base = pos / half * half;                                  // halves of the ring that hold pos and what follows
        if (filled >= base + kRing && filled <= base + kRing + half) return true;
        const uint32_t from = filled == base + half ? filled : base;        // going on by a half, or another place
        const std::vector<float> t = rope_rows(from, base + kRing - from);
        for (uint32_t k = 0; k < kCards; ++k) for (uint32_t p = from; p < base + kRing; p += half) {
            const float* v = t.data() + size_t(p - from) * kRot; const uint32_t slot = p % kRing;
            if (!put(k, c[k].rope + uint64_t(slot) * kRot * 4u, v, size_t(half) * kRot) || (!slot && !put(k, c[k].rope + uint64_t(kRing) * kRot * 4u, v, size_t(kMaxDrafts) * kRot))) return fail("draft: rotary factors");
        }
        filled = base + kRing; return true;
    }
    bool holds(uint32_t a) const { return !ring() || (filled >= a + kMaxDrafts && a + kRing >= filled); }
    // The regions of row r of a verify step from position 2048 on.
    void add_region(uint32_t k, uint32_t r, const uint64_t region[]) {
        for (uint32_t i = 0; i < kLayers; ++i) { c[k].region[r][i] = region[kDraftOf[i]]; c[k].allocs.push_back({region[kDraftOf[i]], region[kDraftOf[i]] + c[k].cache_bytes, "region"}); }
    }
    static bool far_at(uint32_t a) { return a > kLast; }                    // the row before it, whose choice is read, is a far one'''),
('return a >= 1u && a <= kLast && a + kMaxDrafts <= context && pools_of(a) <= pool_list.size(); }','if (!ring()) return a >= 1u && a <= kLast && a + kMaxDrafts <= context && pools_of(a) <= pool_list.size(); return a >= 1u && a + kMaxDrafts <= positions; }\n    uint32_t near(uint32_t a) const { return far_at(a) ? far::near_anchor(a) : a; }'),
('            b.rope = x.rope + uint64_t(a) * kRot * 4u;\n            for (uint32_t i = 0; i < kLayers; ++i) b.cache[i] = x.cache[i], b.pools[i] = x.pools, b.np[i] = pools_of(a);\n            b.pos = a;','            const bool far = far_at(a); const uint32_t at = near(a);\n            if (!holds(a) || (far && !x.region[row][0])) return fail("draft: rotary factors or region of this position");\n            b.rope = x.rope + uint64_t(rope_slot(a)) * kRot * 4u;\n            for (uint32_t i = 0; i < kLayers; ++i) b.cache[i] = far ? x.region[row][i] : x.cache[i], b.pools[i] = x.pools, b.np[i] = pools_of(at);\n            b.pos = at;'),
('k, context, pools_of(a), pool_list.data(), limit};','k, context, pools_of(near(a)), pool_list.data(), limit};'),
('#include "core/hy41_step.hpp"\n','#include "core/hy41_step.hpp"\n#include "core/hy41_far.hpp"\n')])
# ---- engine
sub('tools/hy41_engine.cpp',[
('uint32_t context = 2048, layers = kLayers, start_pos = 0;','uint32_t context = 2048, layers = kLayers, start_pos = 0, cache_form = far::kFar8;'),
('if (a == "--model") model = next();','if (a == "--cache") { const std::string v = next(); if (v != "q8" && v != "q6") die("--cache q8 or q6"); cache_form = v == "q8" ? far::kFar8 : far::kFar6; } else if (a == "--model") model = next();'),
('|| context > kMirrored || layers != kLayers)) die("@draft needs --draft FILE, all layers and a context up to 2048")','|| layers != kLayers)) die("@draft needs --draft FILE and all layers")'),
('    if (any_q8s && context > kMirrored) die("q8s is not yet enabled for striped context");\n','''    const bool far_ctx = context > kTopPositions && fused && on.lin && on.beside && on.q8s;      // positions from 2048 on: packed cache on every card (core/hy41_far.hpp)
    if (far_ctx && std::any_of(arms.begin(), arms.end(), [](const ArmState& a) { return !a.k || !a.on.lin || !a.on.beside || !a.on.q8s; })) die("a context over 2048 needs @k, lin, beside and q8s in every arm");
    if (any_q8s && context > kMirrored && !far_ctx) die("q8s is not enabled for striped context");
'''),
('if (context != kTopPositions || layers != kLayers','if (context < kTopPositions || (context > kTopPositions && !far_ctx) || layers != kLayers'),
('the merged program needs --context 2048, all layers','the merged program needs --context 2048 or more, all layers'),
('    const bool striped_ctx = context > kMirrored;','    const bool striped_ctx = context > kMirrored && !far_ctx;'),
('''        if (!dev.alloc_vram(c, row_sets > 1u ? kRowsInboxBytes : any_split ? kSplitAllBytes : inbox_base + 4096u,''','''        if (!dev.alloc_vram(c, far_inbox + (far_ctx ? far::kInboxBytes : 0u),'''),
('    const uint64_t inbox_base = striped_ctx ? stripe::kBytes : kInboxBytes;\n','    const uint64_t inbox_base = striped_ctx ? stripe::kBytes : kInboxBytes;\n    const uint64_t near_inbox = row_sets > 1u ? kRowsInboxBytes : any_split ? kSplitAllBytes : inbox_base + 4096u, far_inbox = far_ctx ? (near_inbox + 4095u) & ~4095ull : near_inbox;\n'),
('uint64_t qd = 0, part = 0, inputs = 0, thr = 0; };','uint64_t qd = 0, part = 0, inputs = 0, thr = 0; far::Buffers far; };'),
('b[c] = alloc_step(get, context, layers, striped_ctx);','b[c] = alloc_step(get, context, layers, striped_ctx, far_ctx);\n        far::Buffers far_b; if (far_ctx) far_b = far::alloc(get, context, cache_form, layers);'),
('                row_set[c].push_back(q);','                if (far_ctx) q.far = rows.row(far_b, m);\n                row_set[c].push_back(q);'),
('if (!drafter.open(context, sb, head, box,','if (!drafter.open(far_ctx ? far::kRegionTiles * kPool : context, sb, head, box,'),
('return va; }, any_draft8, any_draft16)) die(drafter.error);','return va; }, any_draft8, any_draft16, context)) die(drafter.error);'),
('drafter.add_row(c, m, row_set[c][m].b.cur);','drafter.add_row(c, m, row_set[c][m].b.cur);\n    for (uint32_t c = 0; c < kCards && any_draft && far_ctx; ++c) for (uint32_t m = 0; m < row_sets; ++m) drafter.add_region(c, m, row_set[c][m].far.region);\n    drafter.filled = any_draft && drafter.ring() ? draft::EngineDraft::kRing : 0u;'),
('return p >= kMirrored ? 3u : p >= kTopPositions','return p >= kMirrored && !far_ctx ? 3u : p >= kTopPositions'),
('''        const auto plain = StepBuilder({c, kCards, pc, layers,''','''        const bool far_row = far_ctx && far::is_far(pc); const uint32_t true_pos = pc;
        if (far_row) pc = far::near_pos(pc);                     // built as a short step; far::patch changes the sparse layers, the position patch the window layers
        const auto plain = StepBuilder({c, kCards, pc, layers,'''),
('die("@gate1: no Engram mixing of @trips on card " + std::to_string(c));\n','die("@gate1: no Engram mixing of @trips on card " + std::to_string(c));\n        if (far_row) { far::Buffers fb = row_set[c][m].far; for (uint32_t p = 0; p < kCards; ++p) fb.inbox[p] = peers[p] + far_inbox; if (const std::string e = far::patch(plist, w[c], bs, fb, c, true_pos, m, layers); !e.empty()) die("position " + std::to_string(true_pos) + ", card " + std::to_string(c) + ": " + e); }\n'),
])
sub('tools/hy41_engine_rows.inc',[
('const bool first = forms_1 && one_age < 500u;','const bool first = forms_1 && one_age < 500u && !far::is_far(pos);'),
('const bool first = k == 1u && forms_1 && one_age < 500u;','const bool first = k == 1u && forms_1 && one_age < 500u && !far::is_far(pos);'),
('std::memcpy(in[m].rope, rope_at.data() + size_t(pos + m) * kRopeBytes, kRopeBytes);\n                continue;','if (pos + m < kTopPositions) std::memcpy(in[m].rope, rope_at.data() + size_t(pos + m) * kRopeBytes, kRopeBytes);\n                else { static StepInputs far_rope; fill_rope(far_rope, pos + m); std::memcpy(in[m].rope, far_rope.rope, kRopeBytes); }\n                continue;'),
('if (pos >= kTopPositions) die("@k is built for positions below 2048"); return k;','if (pos >= kTopPositions && !far_ctx) die("@k past position 2048 needs the packed cache"); return k;'),
('for (uint32_t k = forms_1 ? 2u : 1u; k <= A.k; ++k)','for (uint32_t k = forms_1 && !far::is_far(p) ? 2u : 1u; k <= A.k; ++k)'),
('            if (forms_1) build_now(p, 1u, true,','            if (forms_1 && !far::is_far(p)) build_now(p, 1u, true,'),
('        uint32_t k = most(pos, std::min(A.k, last_pos - pos));\n','        uint32_t k = most(pos, std::min(A.k, last_pos - pos));\n        if (any_draft && !drafter.refill(pos, [&](uint32_t c, uint64_t va, const float* v, size_t n) { return upload(c, drafter.c[c].rope, va - drafter.c[c].rope, v, n * 4u); })) die(drafter.error);\n')])
sub('tools/hy41_engine_plans.inc',[
('const bool one = k == 1u && forms_1;','const bool one = k == 1u && forms_1 && !far::is_far(p);'),
('for (uint32_t q = 0; q + k <= kTopPositions; ++q)','for (uint32_t q = far::is_far(p) ? kTopPositions : 0u, end = far::is_far(p) ? context : kTopPositions; q + k <= end; q += far::is_far(p) && q >= 2u * kTopPositions ? 1237u : 1u)')])
