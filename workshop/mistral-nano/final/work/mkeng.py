R='../work/ref/'
w=open(R+'wins.cpp').read(); p=open(R+'pre.cpp').read()
def rep(a,b,n=1):
    global w
    assert w.count(a)==n,(w.count(a),a[:90]); w=w.replace(a,b)
def cut(a,b,s=None):
    s=s or p; i=s.index(a); return s[i:s.index(b,i)]
rep('#include "ops/kernels/vj_prefill_gemm_abi.hpp"\n','')
rep('#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"\n','''#include "ops/kernels/m5n/vj_m5n_ar_prefill_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_attn_prefill_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_gemm_q8_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_moe_prefill_abi.hpp"
''')
pk=cut('    vjhsa::Kernel gemm32, gemm32_crelu2_q8','    vjhsa::Kernel gemv, gemv_hnorm')
rep('    vjhsa::Kernel gemm32, gemm64, gemv,','    // prefill path (kPrefillMinM rows and more)\n'+pk+'    // decode, verify and draft path\n    vjhsa::Kernel gemv,')
rep('    Mat q, k, v, og, o;                      // mixer\n','    Mat qkvo, qkvik, kvik;                   // concatenated mixer projections (q/k/v/og, q/k/v/idx_k, k/v/idx_k slice)\n    Mat q, k, v, og, o;                      // mixer; q, k, v, og, idx_k are row slices of the above\n')
rep('// one token: down with this rank','// down with this rank')
rep('''    // batched GEMM scratch: rotating int8 activation planes and host descriptors
    static constexpr uint32_t kXSlots = 16, kDescs = 8192;
    int8_t* xq = nullptr;
    float* xs = nullptr;
    vjq8_abi::Desc* desc = nullptr;
    uint32_t xslot = 0, ndesc = 0;
''','''    // batched GEMM scratch: rotating int8 activation planes (gemm(): the MTP probe and --legacy-prefill)
    static constexpr uint32_t kXSlots = 16;
    int8_t* xq = nullptr;
    float* xs = nullptr;
    uint32_t xslot = 0;
    // prefill path: Q8 activation planes (codes, scales) of h, sc, h2 and the FFN / mixer outputs, and scratch
    int8_t *phq = nullptr, *pscq = nullptr, *ph2q = nullptr, *hidq = nullptr, *mixq = nullptr, *xnq = nullptr;
    float *phs = nullptr, *pscs = nullptr, *ph2s = nullptr, *hids = nullptr, *mixs = nullptr, *xns = nullptr;
    float *qkvik_out = nullptr, *gdp_ab = nullptr, *lg_part = nullptr, *sk_part = nullptr;
    void* ar_inbox = nullptr;  // the prefill exchange has its own inbox, flags and sequence (Engine::seq_p)
    uint32_t* ar_flags = nullptr;
    vm::PrefillItem* pitems = nullptr;
    uint32_t* pmeta = nullptr;
    int8_t* pmh = nullptr;
    float *phsc = nullptr, *pmpart = nullptr;
    float *mtp_last_h = nullptr, *mtp_ins = nullptr;  // mtp_last_h: written by vj_m5n_mtp_norm_q8, not read (prev is used)
    int8_t* mtp_inq = nullptr;
''')
rep('constexpr uint32_t kGemmMinM = 12;  // from here the tiled Q8 GEMM (weights read once per 32/64 rows) replaces the GEMV\n',
'''constexpr uint32_t kGemmMinM = 12;  // outside the prefill path: from here the tiled Q8 GEMM (32x32) replaces the GEMV
constexpr uint32_t kPrefillMinM = 5;  // from here a trunk forward takes the prefill path; up to 4 rows use the merged launches
constexpr uint32_t kMaxChunk = 32;  // hard limit: a 64-row test preceded memory errors on a card (owner has not cleared more)
static_assert(kPrefillMinM > ops::kGemvQ8FusedMaxM);
''')
rep('pos = 0, seq = 0, gdp_heads','pos = 0, seq = 0, seq_p = 0, slow_rank = 1, gdp_heads')
rep('cells = true, probe = false;','cells = true, probe = false, fast_prefill = true;')
# kernels
load=cut('        k.gemm32 = K(','        k.gdp = K(')
for n in ('vj_m5n_embed_batch','vj_m5n_write_mix_q8'): load=load.replace('K("vj_m5n_glue", "%s")'%n,'K("vj_m5n_prefill_glue", "%s")'%n)
for m,n in (('attn','layernorm_q8'),('attn','sattn_prep_qkvik'),('attn','idx_prep_q'),('moe','router_topk_sk4')):
    a='K("vj_m5n_%s", "vj_m5n_%s")'%(m,n); assert a in load; load=load.replace(a,'K("vj_m5n_prefill_attn_moe", "vj_m5n_%s")'%n)
rep('''        k.gemm32 = K("vj_prefill_gemm_q8", "vj_prefill_gemm_q8_32x64_kernel");
        k.gemm64 = K("vj_prefill_gemm_q8", "vj_prefill_gemm_q8_64x64_kernel");
''',load)
ren=[('s.hq','s.phq'),('s.hs_q','s.phs'),('s.scq','s.pscq'),('s.scs_q','s.pscs'),('s.h2q','s.ph2q'),('s.h2s_q','s.ph2s')]
import re
def rn(t):
    for a,b in ren: t=re.sub(re.escape(a)+r'\b',b,t)
    return t
al=rn(cut('                s.hq = static_cast<int8_t*>','            }\n            s.h = f(s, C * D);'))
rep('''            if (cap >= kGemmMinM) {
''','''            if (cap >= kPrefillMinM) {
''')
rep('                s.desc = static_cast<vjq8_abi::Desc*>(sys.host_alloc(Rank::kDescs * sizeof(vjq8_abi::Desc)));\n',al)
rep('''        L.rank = 0;
        head = gates(''',cut('        // Detect narrowest PCIe uplink','        L.rank = 0;\n        head = gates(')+'''        L.rank = 0;
        head = gates(''')
rep('    void load_block(Rank& s, Block& b, uint32_t i) {',cut('    static Mat row_slice','    Mat concat_cols_sharded_latup')+'\n    void load_block(Rank& s, Block& b, uint32_t i) {')
rep('''            b.q = Q("attn_q.weight");
            b.k = Q("attn_k.weight");
            b.v = Q("attn_v.weight");
            b.og = Q("attn_gate.weight");
''',cut('            const auto mq = L.q8(p + "attn_q.weight"), mk_','            b.o = Q('))
i=p.index('b.qkvik = concat_rows'); i=p.rindex('            const auto mq',0,i)
rep('''            b.q = Q("attn_q.weight");
            b.k = Q("attn_k.weight");
            b.v = Q("attn_v.weight");
            b.o = Q("attn_output.weight");
            b.idx_k = Q("indexer.attn_k.weight");
''',p[i:p.index('            b.idx_q = Q(',i)])
# gemm
rep(cut('    // Same product for many rows: quantize x once into a scratch plane','    // Rows [t, t + 4) of a multi-segment GEMV',w),
    cut('    // Choose deterministic Split-K factor','    // Rows [t, t + 4) of a multi-segment GEMV'))
# prefill block
blk=cut('    vm::ArPrefillKA make_ar_ka','    // ---- taps (dump mode only')
blk=rn(blk).replace('s.head_norm, s.h, nullptr, nullptr)','s.head_norm, head_in(s), nullptr, nullptr)').replace('b.shdown_latup','b.down_lat')
assert blk.count('head_in(s)')==2 and blk.count('b.down_lat')==1
a='''    // High-throughput prefill block (M >= kGemmMinM, M <= 60, strictly <= 32x32 GEMM tiles):'''
assert a in blk
blk=blk.replace(a,'    // Prefill block (kPrefillMinM <= M <= kMaxChunk, strictly <= 32x32 GEMM tiles). It leaves the same state as the decode\n    // blocks: GDP state and conv rings, KV and indexer-key rows, and the final hidden rows in head_in().').replace('qkvo/qkvik/shdown_latup','qkvo/qkvik/down_lat')
rep('    // ---- taps (dump mode only',blk+'    // ---- taps (dump mode only')
rep('        for (auto& s : r) s.ndesc = 0;\n','')
# forward
rep('''        const bool dumping = !dump.empty();
        M = rows;
        cur ^= 1;
        const uint32_t at = pos;
        pos = base;
        for (auto& s : r) {
''','''        const bool dumping = !dump.empty(), fast = prefill_path(rows);
        M = rows;
        cur ^= 1;
        const uint32_t at = pos;
        pos = base;
        if (fast) {
'''+cut('            vm::EmbedBatchKA eb{};','        } else {\n            for (auto& s : r) {\n                for (uint32_t t = 0; t < M; ++t) {')+'''        }
        for (auto& s : r) {
            if (fast) break;
''')
rep('''            run_block(int(i), tag);
            // Long forwards would overrun the AQL ring: submit per block.
            if (M > 4) flush();
        }
        flush();
''','''            if (fast) {
                run_block_prefill(i, tag);
                continue;
            }
            run_block(int(i), tag);
            // Long forwards would overrun the AQL ring: submit per block.
            if (M > 4) flush();
        }
        if (fast) {  // the draft block's attention rows and the last row's logits ride in the same submission
            if (dumping || probe) {
                flush();
                h_rows = get(head_in(r[0]), size_t(M) * D);
                if (dumping) tap("final", h_rows, M);
            }
            if (use_mtp) record_mtp_append_gpu(toks, rows, base);
            if (logits_from < rows) record_argmax(logits_from, rows - logits_from, false);
            flush();
            pos = at;
            return logits_from < rows ? read_argmax(rows - logits_from, margin) : std::vector<int>{};
        }
        flush();
''')
rep('''    // Trunk forward of `rows` tokens at''','''    bool prefill_path(uint32_t rows) const { return fast_prefill && rows >= kPrefillMinM; }
    // Trunk forward of `rows` tokens at''')
rep("the draft block) and returns the greedy next token of rows logits_from..rows-1. Does not move `pos`.","the draft block) and returns the greedy next token of rows logits_from..rows-1. Does not move `pos`.\n    // On the prefill path it also appends the rows to the draft block's attention cache.")
rep('''                mtp_append(ids.data() + base, 0, rows, base);
                if (rows > 4) flush();
''','''                if (!prefill_path(rows)) {  // else done by forward
                    mtp_append(ids.data() + base, 0, rows, base);
                    if (rows > 4) flush();
                }
''')
# main
rep('int chunk = 1, shortlist','int chunk = int(kMaxChunk), shortlist')
rep('no_overlap = false, no_ahead = false;','no_overlap = false, no_ahead = false, legacy_prefill = false;')
rep('''        else if (a == "--draft-test") draft_test''','''        else if (a == "--legacy-prefill") legacy_prefill = true;
        else if (a == "--draft-test") draft_test''')
rep('"[--profile] [--host-kernarg] [--no-ahead] [--devices','"[--profile] [--host-kernarg] [--no-ahead] [--legacy-prefill] [--devices')
rep('''    if (chunk < 1 || chunk > 64) die("--chunk 1..64");
''','''    const auto check_chunk = [](int c) {
        if (c < 1 || c > int(kMaxChunk)) die("chunk must be 1..32 (wider chunks are forbidden until the owner clears them)");
    };
    check_chunk(chunk);
''')
rep('''    e.use_mtp = spec == "mtp" || mtp_probe;
    e.probe = mtp_probe;
    e.cap = std::max<uint32_t>(vm::kMtpDepth + 1, uint32_t(chunk));
''','''    e.probe = mtp_probe;
    e.fast_prefill = !legacy_prefill;
''')
rep('''    e.load(gguf, kdir, devs, profile);
''','')
i=w.index('    // A request line may also set, from there on'); j=w.index('    struct Req {',i)
w=w[:i]+'''    // A request line may also set, from there on, "tune", "merge", "overlap", "prequant", "half", "attn_down", "burst4",
    // "merge_m", "cells", "k" (fixed draft depth, 0 = adaptive) and "gate" (draft confidence decides, up to depth k or 3);
    // and for itself "chunk" (1..32), "spec" (off|mtp), "draft_test": 1, "profile": 1 and "dump": DIR (each defaults to the
    // command line), so that one load of the weights serves many measurements.
'''+w[j:]
rep('k, gate, profile, dump; };\n    const int chunk_max = chunk;\n','k, gate, profile, dump, draft_test; };\n')
rep('field(line, "dump")});','field(line, "dump"), field(line, "draft_test")});')
rep('n, "", "", "", "", "", "", "", "", "", "", "", "", "", ""});','n, "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""});')
rep('''    // Measured acceptance and step times carry over between requests.
''','''    // Buffers and the draft block are sized for the widest chunk and any speculative request.
    const int chunk_default = chunk;
    const std::string spec_default = spec;
    bool has_mtp = spec == "mtp";
    for (const Req& q : reqs) {
        if (!q.chunk.empty()) check_chunk(std::stoi(q.chunk)), chunk = std::max(chunk, std::stoi(q.chunk));
        if (!q.spec.empty() && q.spec != "off" && q.spec != "mtp") die("request spec off|mtp");
        has_mtp |= q.spec == "mtp";
    }
    e.use_mtp = has_mtp || mtp_probe;
    e.cap = std::max<uint32_t>(vm::kMtpDepth + 1, uint32_t(chunk));
    e.load(gguf, kdir, devs, profile);
    // Measured acceptance and step times carry over between requests.
''')
rep('''    const bool has_mtp = spec == "mtp";
''','')
rep(cut('        if (!q.spec.empty()) {','        if (!q.k.empty()) {',w),'''        spec = q.spec.empty() ? spec_default : q.spec;
        e.use_mtp = spec == "mtp" || mtp_probe;
''')
rep('''        if (!q.chunk.empty()) {
            chunk = std::stoi(q.chunk);
            if (chunk < 1 || chunk > chunk_max) die("request chunk above --chunk");
        }
        const bool timed = profile || q.profile == "1";
''','''        chunk = q.chunk.empty() ? chunk_default : std::stoi(q.chunk);
        const bool timed = q.profile.empty() ? profile : q.profile != "0";
        const bool dtest = (q.draft_test.empty() ? draft_test : q.draft_test != "0") && spec == "mtp";
''')
rep('''            warm = true;
        }
        for (auto& s : e.r) s.q.set_profile(timed);
        std::vector<int> truth;
        if (draft_test && spec == "mtp") {''','''            warm = true;
            cool_down();
        }
        std::vector<int> truth;
        if (dtest) {''')
rep('''truth.push_back(e.step(truth.back(), &margin));
        }
''','''truth.push_back(e.step(truth.back(), &margin));
            cool_down();
        }
        for (auto& s : e.r) s.q.set_profile(timed);
''')
rep('''        const auto t1 = Clock::now();
''','''        const auto t1 = Clock::now();
        if (timed) {  // the prompt alone; the totals of the whole request follow at its end
            std::fprintf(stderr, "=== PROFILE %s prefill ===\\n", q.id.c_str());
            print_profile(e);
        }
        const auto td = Clock::now();
''')
rep('ms(t1, t2), (unsigned long long)st.drafted','ms(td, t2), (unsigned long long)st.drafted')
rep('if (draft_test) be.truth','if (dtest) be.truth')
rep('''            if (draft_test)
                std::printf("draft-test %s\\n", gen''','''            if (dtest)
                std::printf("draft-test %s %s\\n", q.id.c_str(), gen''')
rep('\\"prompt_tokens\\":%zu,\\"prefill_ms\\"','\\"prompt_tokens\\":%zu,\\"chunk\\":%d,\\"spec\\":\\"%s\\",\\"prefill_ms\\"')
rep('q.id.c_str(), q.ids.size(), ms(t0, t1)','q.id.c_str(), q.ids.size(), chunk, spec.c_str(), ms(t0, t1)')
open('tools/m5n/vj_m5n_engine.cpp','w').write(w)
inc=open(R+'wins.inc').read(); pi=open(R+'pre.inc').read()
inc=inc.replace('''        s.mtp_in = f(''','''        if (cap >= kPrefillMinM) {
            s.mtp_last_h = f(s, D);
            s.mtp_inq = static_cast<int8_t*>(s.q.alloc(size_t(cap) * 2 * D));
            s.mtp_ins = f(s, size_t(cap) * (2 * D / 32));
        }
        s.mtp_in = f(''',1)
g=rn(cut('    // 100% GPU MTP attention-cache append','    // Attention state of committed positions only',pi))
g=g.replace('    // 100% GPU MTP attention-cache append (records directly into the active AQL stream before flush; zero CPU/PCIe!).','''    // mtp_append for a whole prefill chunk (rows 0..rows-1 of the forward being recorded): same rows of the draft block's
    // KV and indexer-key caches, from the fused Q8 kernels. Recorded only.''')
for a,b in (('mp.h_cur = s.h; mp.prev_h = s.mtp_prev_h;','mp.h_cur = s.hb[cur]; mp.prev_h = s.prev;'),('mp.enorm = s.enorm_d; mp.hnorm = s.hnorm_d;','mp.enorm = s.enorm; mp.hnorm = s.hnorm;'),('s.mtp.attn_norm, s.h, s.mtp_prev_h,','s.mtp.attn_norm, s.hb[cur], s.mtp_last_h,')):
    assert g.count(a)==1,a; g=g.replace(a,b)
inc=inc.replace('    // Attention state of committed positions only',g+'    // Attention state of committed positions only',1)
open('tools/m5n/m5n_spec_engine.inc','w').write(inc)
