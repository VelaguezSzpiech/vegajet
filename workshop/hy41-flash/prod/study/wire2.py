def sub(p,L):
    s=open(p).read()
    for a,b,*n in L:
        n=n[0] if n else 1
        assert s.count(a)==n,(p,s.count(a),a[:200]); s=s.replace(a,b)
    open(p,'w').write(s)
sub('core/hy41_prefill_model.hpp',[
('#include "core/hy41_loader.hpp"\n','#include "core/hy41_far_pre.hpp"\n#include "core/hy41_loader.hpp"\n'),
('    uint64_t iq, iw, score, sel;      // sparse layers past kTopPositions: index query, weights, per-row scores and picks\n','    uint64_t iq, iw, score, sel, stage, key_stage, lists, packed[kLayers], screen[kLayers];      // context over 2048 (core/hy41_far_pre.hpp)\n    uint32_t far_format = 0;\n'),
('        b.iw = f("pre_iw", M * kIdxHeads);\n        b.score = f("pre_score", M * (context / kPool));\n        b.sel = f("pre_sel", M * kTopPools);\n',
 '        b.iw = f("pre_iw", M * kIdxHeads);\n        b.score = f("pre_score", M * far::part_most(context));\n        b.sel = f("pre_sel", M * kTopPools);\n        b.stage = raw("pre_stage", M * kCacheRowBytes);\n        b.key_stage = f("pre_key_stage", M / kPool * kIdxDim);\n        b.lists = f("pre_lists", M * kDim);\n'),
('        b.sparse[l] = raw("sparse", uint64_t(context) * kCacheRowBytes);\n        b.raw[l] = raw("raw", kRawRing * 512u);\n        b.keys[l] = raw("keys", uint64_t(context / kPool) * kIdxDim * kIndexKeyBytes);\n',
 '''        b.sparse[l] = raw("sparse", uint64_t(pf_context) * kCacheRowBytes);
        b.raw[l] = raw("raw", kRawRing * 512u);
        const uint64_t tiles = context > kTopPositions ? key_row((context - 1u) / kPool) + 1u : context / kPool;
        b.keys[l] = raw("keys", tiles * kIdxDim * kIndexKeyBytes);
        if (context > kTopPositions) b.screen[l] = raw("screen", tiles * kScreenBytes), b.packed[l] = raw("far packed", far::packed_bytes(context, far_format));
'''),
('uint32_t layers = kLayers, bool all_logits = true) {\n    ModelBuffers b{}; b.context = context;','uint32_t layers = kLayers, bool all_logits = true, uint32_t far_format = far::kFar8) {\n    ModelBuffers b{}; b.context = context, b.far_format = far_format;'),
('        B.query_norm(G, QueryPreKA{b_.attn.qa, b_.attn.kv, L.q_a_norm, L.kv_a_norm, rope, cache, b_.attn.qr, s_.pos, sp}, "query norm");\n        if (sp) B.index_store(s_.N, PreIndexStoreKA{b_.ik, L.ix_k_norm, L.ix_value, L.ix_gate, L.ix_ape, L.ix_norm, b_.pool_rope, b_.raw[l], b_.keys[l], s_.pos, s_.N, s_.real_n ? s_.real_n : s_.N, 0u});\n','        stores(l);\n'),
('        B.query_norm(s_.N / 32u, QueryPreKA{b_.attn.qa, b_.attn.kv, L.q_a_norm, L.kv_a_norm, sp ? b_.rope_s : b_.rope_w, sp ? b_.sparse[l] : b_.window[l], b_.attn.qr, s_.pos, sp}, "query norm");\n        if (sp) B.index_store(s_.N, PreIndexStoreKA{b_.ik, L.ix_k_norm, L.ix_value, L.ix_gate, L.ix_ape, L.ix_norm, b_.pool_rope, b_.raw[l], b_.keys[l], s_.pos, s_.N, s_.real_n ? s_.real_n : s_.N, 0u});\n    }\n',
'''        stores(l);
    }

    // Normed query, fresh cache rows, raw index rows, index keys. With a context over 2048 the keys take the way over a stage, for their screens and because not every card
    // holds every key; the raw ring only sees pos % 64, and a batch starts at a multiple of 64.
    void stores(uint32_t l) {
        const LayerWeights& L = w_.layer[l]; const bool sp = is_sparse(l), large = b_.context > kTopPositions, far_rows = sp && s_.pos >= kTopPositions; const uint32_t real = s_.real_n ? s_.real_n : s_.N;
        B.query_norm(s_.N / 32u, QueryPreKA{b_.attn.qa, b_.attn.kv, L.q_a_norm, L.kv_a_norm, sp ? b_.rope_s : b_.rope_w, far_rows ? b_.stage : sp ? b_.sparse[l] : b_.window[l], b_.attn.qr, far_rows ? 0u : s_.pos, sp}, "query norm");
        if (!sp) return;
        B.index_store(s_.N, PreIndexStoreKA{b_.ik, L.ix_k_norm, L.ix_value, L.ix_gate, L.ix_ape, L.ix_norm, b_.pool_rope, b_.raw[l], large ? b_.key_stage : b_.keys[l], large ? 0u : s_.pos, s_.N, real, 0u});
        if (large) B.add("vj_hy41_pre_far_keys", s_.N / kPool, 1, 256, far::PreKeysKA{b_.key_stage, b_.keys[l], b_.screen[l], s_.pos, s_.card}, true, "far keys");
        if (far_rows) B.add("vj_hy41_far_pack", s_.N / kPool, 1, 256, far::PackKA{b_.stage, b_.packed[l], s_.pos, real, b_.far_format, 0u}, !large, "far pack");
    }
'''),
])
s=open('core/hy41_prefill_model.hpp').read()
i=s.index('            // Sparse layers past 2048: batched index query'); j=s.index('        } else {\n        const AttendForm at',i)
s=s[:i]+'''            // core/hy41_far_pre.hpp: every card scores its part of the pools, the parts are added like a hidden vector, the attention reads the packed records
            uint64_t lsc = b_.gemm_scratch, lcnt = b_.gemm_count;
            B.dense(b_.attn.qr, {{L.ix_q_b, b_.iq, kIdxHeads * kIdxDim, kTokenMajor, kQ8_0, 512u}}, kQRank, s_.N, lsc, lcnt, true, "index q");
            B.add("vj_hy41_pre_far_query", 1, s_.N, 1024, far::PreQueryKA{b_.iq, b_.iw, L.ix_proj, b_.cur, b_.rope_s, s_.N, 0}, true, "far query");
            const attn::ScanPart p = attn::scan_part((s_.pos + s_.N - 1u) / kPool, s_.card); const uint32_t stride = far::part_most(b_.context);
            B.add("vj_hy41_pre_far_score", (p.n + 255u) / 256u, s_.N / far::kScoreRows, 256, far::PreScoreKA{b_.iq, b_.iw, b_.keys[l], b_.score, s_.pos, s_.N, stride, s_.card, p.t0, p.n0, p.t1, p.n}, true, "far score");
            B.add("vj_hy41_pre_far_pick", 1, s_.N, 256, far::PrePickKA{b_.score, b_.lists, s_.pos, stride, s_.card, p.t0, p.n0, p.t1, p.n, 0u}, true, "far pick");
            exchange("exchange lists", b_.lists, 0);
            B.add("vj_hy41_pre_far_merge", 1, s_.N, 256, far::PreMergeKA{b_.reduced, b_.sel, s_.pos, 0u}, true, "far merge");
            B.add(b_.far_format == far::kFar6 ? "vj_hy41_pre_far_attend6" : "vj_hy41_pre_far_attend8", nh, s_.N, 256, far::PreAttendKA{b_.attn.qh, b_.sparse[l], b_.packed[l], sinks, b_.sel, b_.attn.lat, s_.pos, nh, b_.far_format, far::pools(b_.context)}, true, "far attend");
'''+s[j:]
open('core/hy41_prefill_model.hpp','w').write(s)
s=open('core/hy41_prefill.hpp').read()
i=s.index('// Sparse layers past kTopPositions (ops/kernels/vj_hy41_prefill_long.hip)'); j=s.index('// Exchange by relay',i); s=s[:i]+s[j:]; open('core/hy41_prefill.hpp','w').write(s)
s=open('core/hy41_prefill_bounds.hpp').read()
i=s.index('    { PreLongQueryKA a{};'); j=s.index('    refuse(true);\n    return e;\n}',i)
s=s[:i]+'''    // ---- context over 2048: core/hy41_far_pre.hpp
    const auto batch = [](uint32_t pos, uint32_t N) { return N == far::kPreRows && !(pos % far::kPreRows) && pos + N <= kMaxContext; };
    const auto part = [](uint32_t pos, uint32_t card, uint32_t t0, uint32_t n0, uint32_t t1, uint32_t n) { if (card >= kCards) return false; const attn::ScanPart p = attn::scan_part((pos + far::kPreRows - 1u) / kPool, card); return p.t0 == t0 && p.n0 == n0 && p.t1 == t1 && p.n == n && n; };
    { far::PreKeysKA a{}; if (is("vj_hy41_pre_far_keys", a)) {
        const uint32_t N = x.gx * kPool; refuse(!batch(a.pos, N) || x.gy != 1u || x.block != 256u || a.card >= kCards); if (!batch(a.pos, N)) return e;
        rd(a.from, uint64_t(x.gx) * kIdxDim * 4u); const uint64_t t0 = key_row(a.pos / kPool), t1 = key_row((a.pos + N) / kPool - 1u) + 1ull;
        wr(a.keys + t0 * kIdxDim * 4u, (t1 - t0) * kIdxDim * 4u); wr(a.screen + t0 * kScreenBytes, (t1 - t0) * kScreenBytes); return e;
    } }
    { far::PackKA a{}; if (is("vj_hy41_far_pack", a)) {
        const uint32_t N = x.gx * kPool; refuse(!batch(a.pos, N) || a.pos < kTopPositions || !a.rows || a.rows > N || a.row || a.format > far::kFar6 || x.gy != 1u || x.block != 256u); if (a.pos < kTopPositions) return e;
        rd(a.stage, uint64_t(N) * kCacheRowBytes); wr(a.packed + uint64_t(a.pos / kPool - far::kFirstPool) * far::record(a.format), uint64_t(x.gx) * far::record(a.format)); return e;
    } }
    { far::PreQueryKA a{}; if (is("vj_hy41_pre_far_query", a)) {
        refuse(a.N != far::kPreRows || x.gx != 1u || x.gy != a.N || x.block != 1024u);
        rd(a.w, uint64_t(kIdxHeads) * kDim * 4u); rd(a.cur, uint64_t(a.N) * kDim * 4u); rd(a.rope, uint64_t(a.N) * kRot * 4u);
        rd(a.iq, uint64_t(a.N) * kIdxHeads * kIdxDim * 4u); wr(a.iq, uint64_t(a.N) * kIdxHeads * kIdxDim * 4u); wr(a.iw, uint64_t(a.N) * kIdxHeads * 4u); return e;
    } }
    { far::PreScoreKA a{}; if (is("vj_hy41_pre_far_score", a)) {
        const bool sane = batch(a.pos, a.N) && a.pos >= kTopPositions && part(a.pos, a.card, a.t0, a.n0, a.t1, a.n) && a.stride >= a.n; refuse(!sane || x.gx != (a.n + 255u) / 256u || x.gy * far::kScoreRows != a.N || x.block != 256u); if (!sane) return e;
        rd(a.iq, uint64_t(a.N) * kIdxHeads * kIdxDim * 4u); rd(a.iw, uint64_t(a.N) * kIdxHeads * 4u); rd(a.keys + uint64_t(a.t0) * kIdxDim * 4u, uint64_t(a.n0) * kIdxDim * 4u);
        if (a.n > a.n0) rd(a.keys + uint64_t(a.t1) * kIdxDim * 4u, uint64_t(a.n - a.n0) * kIdxDim * 4u);
        wr(a.score, (uint64_t(a.N - 1u) * a.stride + a.n) * 4u); return e;
    } }
    { far::PrePickKA a{}; if (is("vj_hy41_pre_far_pick", a)) {
        const bool sane = batch(a.pos, x.gy) && a.pos >= kTopPositions && part(a.pos, a.card, a.t0, a.n0, a.t1, a.n) && a.stride >= a.n && a.n <= 90112u; refuse(!sane || x.gx != 1u || x.block != 256u); if (!sane) return e;
        rd(a.score, (uint64_t(x.gy - 1u) * a.stride + a.n) * 4u); wr(a.out, uint64_t(x.gy) * kDim * 4u); return e;
    } }
    { far::PreMergeKA a{}; if (is("vj_hy41_pre_far_merge", a)) {
        refuse(!batch(a.pos, x.gy) || a.pos < kTopPositions || x.gx != 1u || x.block != 256u); rd(a.in, uint64_t(x.gy) * kDim * 4u); wr(a.sel, uint64_t(x.gy) * kTopPools * 4u); return e;
    } }
    { far::PreAttendKA a{}; if (is("vj_hy41_pre_far_attend8", a) || is("vj_hy41_pre_far_attend6", a)) {
        const uint32_t N = x.gy, last = (a.pos + N - 1u) / kPool; const bool sane = batch(a.pos, N) && a.pos >= kTopPositions && a.nh && a.nh <= kMaxHeads && a.pools > last - far::kFirstPool;
        refuse(!sane || a.format != (is("vj_hy41_pre_far_attend6", a) ? far::kFar6 : far::kFar8) || x.gx != a.nh || x.block != 256u); if (!sane) return e;
        rd(a.qh, uint64_t(N) * a.nh * kKvRow * 4u); rd(a.home, uint64_t(far::kFirstPool) * far::kTileBytes); rd(a.packed, uint64_t(last - far::kFirstPool + 1u) * far::record(a.format)); rd(a.sinks, uint64_t(a.nh) * 4u);
        rd(a.sel, uint64_t(N) * kTopPools * 4u); wr(a.lat, uint64_t(N) * a.nh * kKvRank * 4u); return e;
    } }
'''+s[j:]
open('core/hy41_prefill_bounds.hpp','w').write(s)
sub('tools/hy41_prefill_engine.cpp',[
('want(i, {{"index k", 1}, {"index store", 1}});','{ want(i, {{"index k", 1}, {"index store", 1}}); if (g_far_context) want(i, {{"far keys", 1}}); if (pos >= kTopPositions) want(i, {{"far pack", 1}}); }'),
('want(i, {{"index q", 1}, {"long query", 1}, {"index score", 1}, {"index pick", 1}, {"long attend", 1}});','want(i, {{"index q", 1}, {"far query", 1}, {"far score", 1}, {"far pick", 1}, {"exchange lists", 2}, {"far merge", 1}, {"far attend", 1}});'),
('static void check_counts(','static bool g_far_context = false;      // context over 2048: set by the prompt reader (tools/hy41_prompt.cpp)\nstatic void check_counts('),
('    if (layers < 1 || layers > kLayers || context % 32u || context > kMirrored)\n        die("layers 1..42; context a multiple of 32, <= " + std::to_string(kMirrored) + " (tail mode: positions from 2048 decode one by one)");',
 '    if (layers < 1 || layers > kLayers || context % 32u || context > kTopPositions)\n        die("layers 1..42; context a multiple of 32 up to 2048: longer texts are read by the unified program (hy41_merged)");'),
])
# ---- prompt reader
s=open('tools/hy41_prompt.hpp').read()
s=s.replace('        std::function<void(const std::string&)> stop; ','        std::function<void(const std::string&)> stop; ',1)
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a[:160]); s=s.replace(a,b)
r('#include "core/hy41_step.hpp"\n','#include "core/hy41_far_step.hpp"\n#include "core/hy41_step.hpp"\n')
r('static void plan(Room& room, uint32_t way, uint32_t context, uint32_t rows);','static void plan(Room& room, uint32_t way, uint32_t context, uint32_t rows, uint32_t far_format);')
r('const uint64_t scratch[kCards], uint64_t scratch_bytes);      // after loading','const uint64_t scratch[kCards], uint64_t scratch_bytes, const std::vector<far::Buffers>& far);      // far: packed caches of a context over 2048. After loading')
r('    uint32_t read(const std::vector<uint32_t>& tokens, Times& t);','    // from: tokens whose rows the caches hold already, a multiple of 64. progress(tokens read, milliseconds): after every batch, on idle cards; it may take its time.\n    uint32_t read(const std::vector<uint32_t>& tokens, Times& t, uint32_t from = 0, const std::function<void(uint32_t, double)>& progress = {});')
open('tools/hy41_prompt.hpp','w').write(s)
s=open('tools/hy41_prompt.cpp').read()
r('void Prompt::plan(Room& room, uint32_t way, uint32_t context, uint32_t rows) {\n    use_way(way);','void Prompt::plan(Room& room, uint32_t way, uint32_t context, uint32_t rows, uint32_t far_format) {\n    use_way(way);')
r('s != "raw" && s != "keys") room.add(c, "prefill buffers", (bytes + 3u) & ~3ull); return uint64_t(4096); }, c, rows, context, kLayers, false);','s != "raw" && s != "keys" && s != "screen" && s != "far packed") room.add(c, "prefill buffers", (bytes + 3u) & ~3ull); return uint64_t(4096); }, c, rows, context, kLayers, false, far_format);')
r('if (f.small) mods.push_back("vj_hy41_prefill_small");','if (f.small) mods.push_back("vj_hy41_prefill_small"); if (p.h.context > kTopPositions) mods.push_back("vj_hy41_pre_far"); rp::g_far_context = p.h.context > kTopPositions;')
r('const uint64_t scratch[kCards], uint64_t scratch_bytes) {','const uint64_t scratch[kCards], uint64_t scratch_bytes, const std::vector<far::Buffers>& far) {')
r('{"raw", &StepBuffers::raw}, {"keys", &StepBuffers::keys}};','{"raw", &StepBuffers::raw}, {"keys", &StepBuffers::keys}, {"screen", &StepBuffers::screen}}; uint32_t packed_at = 0; const bool large = p.h.context > kTopPositions; if (large && far.size() != kCards) p.stop("no packed caches");')
r('            const auto i = caches.find(n); if (i == caches.end()) return own(n, bytes);','''            if (!std::strcmp(n, "far packed")) { while (packed_at < kLayers && !far[c].packed[packed_at]) ++packed_at; if (packed_at == kLayers || far[c].context != p.h.context) p.stop("no packed cache of the decode engine"); const uint64_t va = far[c].packed[packed_at++];
                if (!p.h.copies->span(c, va, bytes)) p.stop("packed cache: " + p.h.copies->error); p.bounds[c].add(va, bytes, n, pre::RegionKind::Buffer); return va; }
            const auto i = caches.find(n); if (i == caches.end()) return own(n, bytes);''')
r('p.b[c] = pre::alloc_model(get, c, p.N, p.h.context, kLayers, false); for','p.b[c] = pre::alloc_model(get, c, p.N, p.h.context, kLayers, false, large ? far[c].format : 0u); for')
r('|| p.b[c].keys[l] != step[c].keys[l]) p.stop(','|| p.b[c].keys[l] != step[c].keys[l] || (large && is_sparse(l) && (p.b[c].screen[l] != step[c].screen[l] || p.b[c].packed[l] != far[c].packed[l]))) p.stop(')
r('meets(step[c].sparse[l], uint64_t(p.h.context) * kCacheRowBytes) || meets(step[c].raw[l], kRawRing * 512u) || meets(step[c].keys[l], uint64_t(p.h.context / kPool) * kIdxDim * kIndexKeyBytes);',
  'meets(step[c].sparse[l], uint64_t(std::min(p.h.context, kTopPositions)) * kCacheRowBytes) || meets(step[c].raw[l], kRawRing * 512u) || meets(step[c].keys[l], uint64_t(large ? key_row((p.h.context - 1u) / kPool) + 1u : p.h.context / kPool) * kIdxDim * kIndexKeyBytes) || (large && is_sparse(l) && (meets(step[c].screen[l], 1u) || meets(far[c].packed[l], far::packed_bytes(p.h.context, far[c].format))));')
r('for (const bool more : {true, false}) { p.build(p.lists[s], s, 0u, p.N, 1u, more);','for (const uint32_t at : {0u, p.h.context - p.N}) for (const bool more : {true, false}) { p.build(p.lists[s], s, at, p.N, 1u, more);')
r('uint32_t Prompt::read(const std::vector<uint32_t>& tok, Times& t) {','uint32_t Prompt::read(const std::vector<uint32_t>& tok, Times& t, uint32_t from, const std::function<void(uint32_t, double)>& progress) {')
r('batches * p.N > p.h.context) p.stop(','from % p.N || from >= n || batches * p.N > p.h.context) p.stop(')
r('    if (p.tag > pre::kRelayTagMost - 100000u) p.stop("too many relay exchanges in one process"); const auto us','    const uint32_t first_batch = from / p.N, tag_most = pre::kRelayTagMost - 100000u; const auto us')
r('t = {}; t.batches = batches;','t = {}; t.batches = batches - first_batch;')
r('p.read_rows(p.rows[0], tok, 0u); });','p.read_rows(p.rows[first_batch & 1u], tok, from); });')
r('    for (uint32_t c = 0; c < kCards; ++c) for (uint32_t l = 0; l < kLayers; ++l) if (!is_sparse(l)) p.fill0(c, p.b[c].window[l], kWindowRing * kCacheRowBytes); else p.fill0(c, p.b[c].sparse[l], uint64_t(p.h.context) * kCacheRowBytes), p.fill0(c, p.b[c].raw[l], kRawRing * 512u), p.fill0(c, p.b[c].keys[l], uint64_t(p.h.context / kPool) * kIdxDim * kIndexKeyBytes);',
  '    const uint32_t near = std::min(p.h.context, kTopPositions);      // rows behind it are never read before they are written\n    if (!from) for (uint32_t c = 0; c < kCards; ++c) for (uint32_t l = 0; l < kLayers; ++l) if (!is_sparse(l)) p.fill0(c, p.b[c].window[l], kWindowRing * kCacheRowBytes); else p.fill0(c, p.b[c].sparse[l], uint64_t(near) * kCacheRowBytes), p.fill0(c, p.b[c].raw[l], kRawRing * 512u), p.fill0(c, p.b[c].keys[l], uint64_t(near / kPool) * kIdxDim * kIndexKeyBytes);')
r('first.get(); if (!p.rows[0].error.empty()) p.stop(p.rows[0].error);','if (p.tag > tag_most) p.tag = 2u - (p.tag & 1u);      // the boxes hold nothing of an earlier round\n    const uint32_t s0 = first_batch & 1u; first.get(); if (!p.rows[s0].error.empty()) p.stop(p.rows[s0].error);')
r('p.build(p.lists[0], 0, 0, real(0), p.tag, batches > 1u);','p.build(p.lists[s0], s0, from, real(first_batch), p.tag, batches > first_batch + 1u);')
r('for (const auto& q : Impl::inputs(p.b[c], p.rows[0])) p.up(','for (const auto& q : Impl::inputs(s0 ? p.b2[c] : p.b[c], p.rows[s0])) p.up(')
r('    for (uint32_t i = 0; i < batches; ++i) {\n        const uint32_t s = i & 1u,','    const auto wrapped = [&](uint32_t tag) { return tag > tag_most ? 2u - (tag & 1u) : tag; };\n    for (uint32_t i = first_batch; i < batches; ++i) {\n        const uint32_t s = i & 1u,')
r('real(i + 1u), x.next, i + 2u < batches); });','real(i + 1u), wrapped(x.next), i + 2u < batches); });')
r('        p.tag = x.next; for (uint32_t c = 0; c < kCards; ++c) { uint32_t st = 1;','        p.tag = wrapped(x.next); if (p.tag != x.next && more) for (uint32_t c = 0; c < kCards; ++c) p.up(c, p.b[c].inbox, empty.data(), box_bytes(p.N));      // tags start again: idle cards, empty boxes\n        for (uint32_t c = 0; c < kCards; ++c) { uint32_t st = 1;')
i=s.index('if (!std::isfinite(best[c].v)) p.stop("the best value is not finite"); } }'); e='if (!std::isfinite(best[c].v)) p.stop("the best value is not finite"); } }'
s=s[:i]+e+'\n        if (progress) progress(std::min(n, (i + 1u) * p.N), us(t1, Clock::now()) / 1e3);'+s[i+len(e):]
r('#include "core/hy41_prefill_bounds.hpp"\n','#include "core/hy41_far_pre.hpp"\n#include "core/hy41_far_step.hpp"\n#include "core/hy41_prefill_bounds.hpp"\n')
open('tools/hy41_prompt.cpp','w').write(s)
sub('tools/hy41_engine.cpp',[('prompt.attach(w, b, prompt_weights, q8s_scratch, kQ8sStageScratchBytes);','std::vector<far::Buffers> packed; if (far_ctx) for (uint32_t c = 0; c < kCards; ++c) packed.push_back(row_set[c][0].far);\n        prompt.attach(w, b, prompt_weights, q8s_scratch, kQ8sStageScratchBytes, packed);')])
