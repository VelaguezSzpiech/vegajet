// SPDX-License-Identifier: AGPL-3.0-only
// Greedy raw decode of Mistral 5 Nano (M=1) from the published Q8_0 + MXFP4 GGUF, TP=3 even plan, on gfx906.
// Run only under gpuq. Build and run: tools/m5n/build_engine.sh.
//
// Each token is written as one AQL stream per rank (one doorbell); the two partial-sum exchanges per block are
// BAR0 all-reduce kernels, so the host only waits for the token and picks the argmax of the three ranks.
#if defined(M5N_LOAD_SSE2) && defined(__SSE2__)
#include <emmintrin.h>
#if defined(M5N_PACKED) && defined(__SSSE3__)
#include <tmmintrin.h>
#endif
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <csignal>
#include <deque>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <thread>
#include <vector>

#include "core/m5n_model.hpp"
#include "core/m5n_spec.hpp"
#include "ops/gemv_q8_fused.hpp"
#include "ops/kernels/m5n/m5n_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_ar_prefill_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_attn_prefill_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_gemm_q8_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_draft_head_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_gemv_m_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_cache_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_lanes_abi.hpp"
#include "tools/m5n/m5n_resident.hpp"
#include "tools/m5n/m5n_rslora.hpp"
#include "tools/m5n/m5n_pages.hpp"
#include "tools/m5n/m5n_draft_map.hpp"
#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_moe_prefill_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_set_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_mtp_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_stage_abi.hpp"
#include "ops/kernels/vj_m5n_gdp_abi.hpp"
#include "ops/kernels/m5n/vj_m5n_gdp_replay_abi.hpp"
#include "tools/m5n/m5n_heat.hpp"
#include "tools/m5n/m5n_hsa.hpp"
#include "tools/m5n/m5n_lane_tiles.hpp"
#include "tools/m5n/m5n_prompt_cache.hpp"

using namespace vegajet;
using ops::GemvQ8FusedKA;
namespace vm = vegajet::m5n;
namespace mk = ::m5n;

namespace {

using vjhsa::die;

constexpr uint32_t D = vm::kDim, R = vm::kRanks;

// ---------------------------------------------------------------- GGUF decode (lossless)
struct Loader {
    GgufFile g;
    vm::NanoRsLoRA adapter;
    std::map<std::string, const vm::TensorRule*> rule;
    vm::Plan plan;
    uint32_t rank = 0;

    void open(const std::string& path) {
        if (!g.open(path)) die(g.error());
        plan = vm::make_plan(g);
        if (!plan.ok()) die("plan: " + plan.error);
        for (const auto& t : plan.tensors) rule[t.name] = &t;
    }
    const GgufTensorInfo& info(const std::string& n) {
        const GgufTensorInfo* t = g.tensor(n);
        if (!t) die("missing tensor " + n);
        return *t;
    }
    const uint8_t* data(const std::string& n) {
        auto& source = adapter.source(g, n);
        const auto* desc = source.tensor(n);
        const uint8_t* p = desc ? source.tensor_data(*desc) : nullptr;
        if (!p) die("cannot map " + n + ": " + source.error());
        return p;
    }
    void done(const std::string& n, const uint8_t* p) { adapter.source(g, n).release(p, info(n).n_bytes()); }

    // Index ranges of this rank along the split axis (whole axis if replicated).
    std::vector<vm::Segment> segs(const std::string& n) {
        const vm::TensorRule& t = *rule.at(n);
        if (t.axis < 0) return {{0, t.shape[0]}};
        return t.seg[rank];
    }
    int axis(const std::string& n) { return rule.at(n)->axis; }

    // fp32 tensors (F32 in the file), rank slice along the outermost axis.
    std::vector<float> f32(const std::string& n) {
        if (info(n).type != 0) die(n + " is not F32");
        const auto& t = *rule.at(n);
        uint64_t row = 1;
        for (size_t d = 1; d < t.shape.size(); ++d) row *= t.shape[d];
        const float* p = reinterpret_cast<const float*>(data(n));
        std::vector<float> out;
        if (t.axis > 0) die(n + ": column split of an fp32 tensor");
        for (const auto& s : segs(n)) out.insert(out.end(), p + s.begin * row, p + (s.begin + s.len) * row);
        return out;
    }
    // Q8_0 -> int8 plane + fp16 scale plane of the rank's rows and columns.
    struct Q8 {
        std::vector<int8_t> q;
        std::vector<uint16_t> d;
        uint32_t rows = 0, cols = 0;
    };
    Q8 q8(const std::string& n) {
        if (info(n).type != 8) die(n + " is not Q8_0");
        const auto& t = *rule.at(n);
        if (t.shape.size() != 2) die(n + " is not a matrix");
        const uint64_t C = t.shape[1];
        std::vector<vm::Segment> rs{{0, t.shape[0]}}, cs{{0, C}};
        if (t.axis == 0) rs = segs(n);
        if (t.axis == 1) cs = segs(n);
        const uint8_t* p = data(n);
        Q8 o;
        for (const auto& s : cs) o.cols += uint32_t(s.len);
        for (const auto& s : rs) o.rows += uint32_t(s.len);
        o.q.resize(size_t(o.rows) * o.cols);
        o.d.resize(size_t(o.rows) * o.cols / 32);
        size_t qi = 0, di = 0;
        for (const auto& r : rs)
            for (uint64_t row = r.begin; row < r.begin + r.len; ++row)
                for (const auto& c : cs)
                    for (uint64_t b = c.begin / 32; b < (c.begin + c.len) / 32; ++b) {
                        const uint8_t* blk = p + (row * (C / 32) + b) * 34;
                        std::memcpy(&o.d[di++], blk, 2);
                        std::memcpy(&o.q[qi], blk + 2, 32);
                        qi += 32;
                    }
        done(n, p);
        return o;
    }
    // One expert matrix [rows][cols] of an MXFP4 bank -> VJ_E2M1_G32 record (u32 codes, then fp16 scales).
    void expert(const std::string& n, const uint8_t* base, uint32_t e, uint8_t* rec) {
        const auto& t = *rule.at(n);
        const uint64_t R0 = t.shape[1], C0 = t.shape[2];
        vm::Segment r{0, R0}, c{0, C0};
        if (t.axis == 1) r = t.seg[rank][0];
        if (t.axis == 2) c = t.seg[rank][0];
        uint32_t* codes = reinterpret_cast<uint32_t*>(rec);
        uint8_t* scale = rec + r.len * c.len / 2;  // VJ_E2M1_G32: the UE8M0 exponent bytes as published
        for (uint64_t i = 0; i < r.len; ++i)
            for (uint64_t b = 0; b < c.len / 32; ++b) {
                const uint8_t* blk = base + ((e * R0 + r.begin + i) * (C0 / 32) + c.begin / 32 + b) * 17;
                uint32_t* w = codes + (i * (c.len / 32) + b) * 4;
#ifdef M5N_PACKED
                // Recode both signs of zero and the 14 other E2M1 values for e2m1_twice().
                alignas(16) static constexpr uint8_t map[]{5, 11, 6, 12, 13, 14, 7, 15, 5, 4, 9, 3, 2, 1, 8, 0};
#endif
#if defined(M5N_LOAD_SSE2) && defined(__SSE2__) && (!defined(M5N_PACKED) || defined(__SSSE3__))
                // GGUF byte j holds codes j and j+16. Each little-endian
                // 16-bit pair supplies one consecutive byte in each half.
#ifdef M5N_PACKED
                const auto raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
                const auto lut = _mm_load_si128(reinterpret_cast<const __m128i*>(map));
                const auto mask = _mm_set1_epi8(15);
                const auto x = _mm_or_si128(_mm_shuffle_epi8(lut, _mm_and_si128(raw, mask)),
                    _mm_slli_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask)), 4));
#else
                const auto x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
#endif
                const auto mid = _mm_srli_epi16(x, 4);
                const auto lo = _mm_or_si128(_mm_and_si128(x, _mm_set1_epi16(15)),
                                             _mm_and_si128(mid, _mm_set1_epi16(240)));
                const auto hi = _mm_or_si128(_mm_and_si128(mid, _mm_set1_epi16(15)),
                                             _mm_and_si128(_mm_srli_epi16(x, 8), _mm_set1_epi16(240)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(w), _mm_packus_epi16(lo, hi));
#else
                w[0] = w[1] = w[2] = w[3] = 0;
                for (uint32_t k = 0; k < 32; ++k) {
                    const uint32_t nib = k < 16 ? blk[1 + k] & 15u : blk[1 + k - 16] >> 4;
#ifdef M5N_PACKED
                    w[k / 8] |= uint32_t(map[nib]) << (4 * (k % 8));
#else
                    w[k / 8] |= nib << (4 * (k % 8));
#endif
                }
#endif
                scale[i * (c.len / 32) + b] = blk[0];
            }
    }
};

// ---------------------------------------------------------------- device side
struct Mat { // Q8 with separate code and scale planes
    int8_t* q = nullptr;
    uint16_t* d = nullptr;
    uint32_t rows = 0, cols = 0;
    bool packed = false;
};
struct Kernels {
#ifdef M5N_FULL_CHUNK
    vjhsa::Kernel full_chunk;
#endif
#ifdef M5N_PACKED_SCORE
    vjhsa::Kernel packed_score[2];
#endif
#ifdef M5N_STACKED_SELECT
    vjhsa::Kernel stacked_select;
#endif
    vjhsa::Kernel gdp_replay, radix_slab, radix_merge, block_score, block_remap;
    // prefill path (kPrefillMinM rows and more)
    vjhsa::Kernel gemm32, gemm32_crelu2_q8, gemm32_splitq8;
    vjhsa::Kernel gemm32_l2, gemm32_crelu2_q8_l2, gemm32_splitq8_l2;
    vjhsa::Kernel gemm32_sk, gemm32_sk_l2, sk_reduce_fp32, sk_reduce_crelu2_q8, sk_reduce_splitq8;
    vjhsa::Kernel router_gemm_bf16, router_gemm_f32, router_sk4;
    vjhsa::Kernel gdp_gates_v2, gdp_prep_fast, gdp_recur16, gdp_finish_q8;
    vjhsa::Kernel ar_recv_writemix_q8, ar_recv_latnorm_q8, ar_rsag_writemix_q8;
    vjhsa::Kernel router_plan_fast, moe_up_p01_push, moe_up_b2, moe_down_p01, moe_down_b2, moe_reduce_push_f16;
    vjhsa::Kernel state_copy, page_copy;
    vjhsa::Kernel idx_score_batch, attn_chunk_fast, attn_merge_q8, mtp_prep_q8, mtp_norm_q8, sattn_prep_kvik;
    vjhsa::Kernel embed_batch, write_mix_q8, layernorm_q8, sattn_prep_qkvik, idx_prep_q;
    // --fast-m: verify steps of 2..4 rows; gemv_fast by rows, up_lat_fast and stage2_fast for 2 and for up to 4 rows
    vjhsa::Kernel gemv_fast[vm::kLaneMaxRows + 1], stage1_fast, stage2_fast[2], down_mix_fast, up_lat_fast[2], ar_mix_fast, write_mix_fast, attn_merge_fast;
    // --lanes: steps over several chats; stage2_lanes for up to 4 and up to 8 rows
    vjhsa::Kernel stage1_lanes, recur_lanes, stage2_lanes[2], up_lat_lanes, idx_score_lanes, idx_select_lanes, attn_chunk_lanes, attn_merge_lanes;
    vjhsa::Kernel up_lat_wide, stage1_lanes_quick;  // --step-opts
    vjhsa::Kernel up_lat_wide8[2];  // --step-opts up-wide8 (6, 8 rows)
    vjhsa::Kernel gemv_split[4], stage1_split;  // --step-opts router-split (5..8 rows)
    vjhsa::Kernel gemm32_wide, gemm32_wide_sk, router_gemm_wide;   // --step-opts pre-gemm, pre-router-gemm (prefill)
    vjhsa::Kernel stage1_quick1, up_lat_wide1;   // --step-opts router-quick1, up-wide1 (one row)
    vjhsa::Kernel draft_pack, draft_screen, draft_rerank, draft_top2;  // --draft-screen
    // decode, verify and draft path
    vjhsa::Kernel gemv, gemv_hnorm, gemv_act, gemv_set, gemv_set_f32, gemv_set4, attn_down, gemv_set_m, gemv_set_m_f32, mtp_front, stage1_m, stage2_m, ar_mix_m, stage1, stage2, ar_mix, down_mix, up_lat, fmv_bf16, gdp, gdp_prep, gdp_recur, gdp_finish, mix, embed, argmax_part, argmax_final, allreduce, reduce_allreduce, act, fmv, layernorm, kv_append, attn_q, idx_prep, idx_score, idx_select, attn_chunk, attn_merge, quant, router, plan, up, down, reduce, norm;
};
struct Gates {
    float g[3];
};
struct Write {
    float keep[3], write[3];
};
struct Block {
#ifdef M5N_RADIX
    bool reuse_previous=false;
    uint32_t* prior_indices=nullptr;
    mutable vm::LaneRows prior_rows{};
#endif
    char mixer, ffn;
    float* attn_norm;
    Gates attn_read, ffn_read, moe_read;
    Write attn_write, ffn_write;
    float *ffn_norm = nullptr, *pre_exp_norm = nullptr, *routed_norm = nullptr, *gate = nullptr, *bias = nullptr;
    Mat qkvo, qkvik, kvik;                   // concatenated mixer projections (q/k/v/og, q/k/v/idx_k, k/v/idx_k slice)
    Mat q, k, v, og, o;                      // mixer; q, k, v, og, idx_k are row slices of the above
    vm::GdpKA gdp{};
    Mat idx_k, idx_q;                        // sparse attention: indexer projections
    float *idx_proj = nullptr, *qn_w = nullptr, *qn_b = nullptr, *kn_w = nullptr, *kn_b = nullptr;
#ifdef M5N_V4
    uint8_t* v4=nullptr;
#endif
    uint8_t *kv = nullptr, *ikey = nullptr;  // int8 KV and indexer-key caches
    Mat up, down, lat_down, lat_up;          // dense / shared / latent
    Mat down_lat;                            // down with this rank's 256 columns of lat_up appended
    bool gate_bf16 = false;
    uint8_t *w1 = nullptr, *w2 = nullptr;
    uint64_t stride = 0;
    uint32_t hs = 0;
};

#ifdef M5N_PACKED
#if !defined(M5N_TEN) || !defined(M5N_WIDE30) || !defined(M5N_WAVE_SPLIT)
#error Packed swarm requires the 30-row ten-lane kernels
#endif
static constexpr bool kCompact = true;
#else
static constexpr bool kCompact = false;
#endif
#ifdef M5N_PACKED
// Only the draft block uses a sliding window. Target attention keeps all positions.
static constexpr unsigned dwindow = 128;
struct MultiIn {
    const int8_t* q;
    const uint16_t* d;
    const float* enorm;
    const float* hnorm;
    float* x;
    const float* hist[20];
    uint32_t tok[20];
};
struct MultiPick {
    const float* logits;
    uint32_t* ids;
    float* values;
    uint32_t rows;
};
static_assert(sizeof(MultiIn) == 280 && sizeof(MultiPick) == 32);
struct DraftRows {
    vm::LaneRows loc;
    unsigned window;
    unsigned* selected;
};
static_assert(sizeof(DraftRows) == 184 && mk::kAttnTopk == 2048);
static constexpr unsigned ring = 2048, pitch = 2 * ring, live_bytes = ring * mk::kKvRow;
#endif
struct Rank {
    vjhsa::Kernel row_mix, recent, row_down[2];
#ifdef M5N_INT8_ROWS
    vjhsa::Kernel latent_i8;
#endif
    uint8_t *mtp_cache = nullptr, *zeros = nullptr;
    vjhsa::Kernel front, pair;
    vjhsa::Kernel norm3072;
    vjhsa::Kernel sp[80], red[80], packed32[4], packedwide[2], short_set;
    float* tmp;
#ifdef M5N_PACKED
    vjhsa::Kernel group[2], xup[2], fuse8[2], pick, grid[4];
#endif
#ifdef M5N_WAVE_SPLIT
    vjhsa::Kernel split[4][3], pure5, direct[vm::kLaneMaxRows + 1], ep;
    int8_t* norm_q;
    float *norm_d, *partial;
#endif
    vjhsa::Queue q;
    Kernels k;
    std::vector<Block> blocks;
    Block mtp;                                // blk.40 (--spec mtp)
    Mat out, embd, out_short, eh_proj;
    uint32_t short_base = 0;
    // batched GEMM scratch: rotating int8 activation planes (gemm(): the MTP probe and --legacy-prefill)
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
    uint8_t *cache_page = nullptr, *cache_slot = nullptr;  // prompt cache: pages of attention rows, checkpoints
    uint32_t* cache_table = nullptr;                       // host memory: (chunk, page) pairs of a copy
    float* cache_prev = nullptr;                           // the hidden row a checkpoint brought back
    float *enorm = nullptr, *hnorm = nullptr, *hb[3] = {}, *hzero = nullptr, *lane_h = nullptr;  // hb: final hidden rows of the last three forwards including one deferred step
    const float* prev = nullptr;  // hidden state before the next token
    float *shared_norm = nullptr, *mtp_in = nullptr, *mtp_x = nullptr, *rec = nullptr;
    float* head_norm = nullptr;
    // scratch for Engine::cap rows; u = mixer partial [3072] followed by the latent partial [768] (one all-reduce)
    uint8_t *hq, *h2q, *scq, *headq;  // Q8 forms of h, h2, sc and the head's input: one token, or the rows of a fast verify step
    int8_t* fxq;                      // Q8 form of the FFN hidden values or the attention output (fast verify step)
    float* fxd;
    uint32_t *wbits = nullptr, *cand = nullptr;  // --draft-screen: 1-bit copy of `out`, candidates and their logits
    uint16_t* wscale = nullptr;
    float* cand_lg = nullptr;
    float *S, *h, *h2, *sc, *proj, *mixv, *u, *part, *latup, *latn, *hid, *hid2, *logits, *q_att, *o_att;
    float *kf, *vf, *ikf, *ikn, *xn, *iqf, *wp, *iw, *score, *apart, *astat;
    uint8_t *qrow, *iqrow;
    uint32_t* sel;
    float *lg, *z, *zs, *rw, *hsc, *mpart;
    int8_t *zq, *mh;
    int32_t* ids;
    mk::Item* items;
    uint32_t *tokref, *nitems;
    float* inbox;
    uint64_t* cells;  // [class][bank][sender][kCellTiles][1024]
    uint32_t* flags;
    uint32_t* top;     // per-group argmax results
    uint32_t* result;  // host: argmax bits, token
    uint32_t* status;  // host: all-reduce timeout
    uint32_t* routed;  // Stage1SplitKA
};

constexpr uint32_t kItemCap = 10, kChunk = 4, kMaxHs = 1408;
constexpr uint32_t kQ8Row = D + D / 32 * 4;  // bytes of a normed read in Q8 form: codes, then fp32 scales
constexpr uint32_t kLatShare = vm::kLatentDim / R;  // columns of the latent up projection per rank
constexpr uint32_t kGemmMinM = 12;  // outside the prefill path: from here the tiled Q8 GEMM (32x32) replaces the GEMV
constexpr uint32_t kPrefillMinM = 5;  // from here a trunk forward takes the prefill path; up to 4 rows use the merged launches
constexpr uint32_t kMaxChunk = 32;  // hard limit: a 64-row test preceded memory errors on a card (owner has not cleared more)
static_assert(kPrefillMinM > ops::kGemvQ8FusedMaxM);
#ifdef M5N_LONG_SWARM
constexpr uint32_t kCtxCap = 250880u * vm::kLaneMaxLanes;
constexpr bool kResident = true;
#else
constexpr uint32_t kCtxCap = 65536;
constexpr bool kResident = false;
#endif
constexpr uint32_t kAttnMaxChunk = 16, kMaxAttnHeads = 6;  // cache rows allocated per sparse layer
constexpr uint32_t kLaneCellClasses = vm::kCellClasses + 2 * (vm::kLaneMaxRows - vm::kFastMaxM);  // two more per row count above 4
constexpr uint32_t kExchangeTiles = std::max(vm::kLaneMaxRows, vm::kCellTiles);
constexpr uint32_t kDraftLanes = vm::kDraftBatch;

volatile std::sig_atomic_t stop_signal = 0;
int stdout_pipe = -1;  // the flags of stdout if it is a pipe
// From here on no write may wait for a reader who has stopped reading (fcntl is safe in a signal handler).
void on_stop_signal(int s) {
    stop_signal = s;
    if (stdout_pipe >= 0) fcntl(1, F_SETFL, stdout_pipe | O_NONBLOCK);
}
// Called between steps and between the tensors of the load only, on the main thread: nothing is running on the cards there.
void stop_if_asked() {
    if (!stop_signal) return;
    std::fprintf(stderr, "vj_m5n_engine: stopped by signal %d\n", int(stop_signal));
    vjhsa::quit(128 + int(stop_signal));
}

struct Engine {
#ifdef M5N_PACKED
    bool full_fixture = false;
    static void draft_copy(Rank& s, void* out, const void* from, uint32_t bytes, bool barrier = true) {
        if (bytes)
            s.q.dispatch(s.k.state_copy, vm::StateCopyKA{(uint64_t)out, (uint64_t)from, bytes, 0}, barrier,
                         (bytes + 4095) / 4096);
    }
    void import_plane(void* dst, void* src, size_t len) {
        for (auto& s : r) {
            if (dst == s.mtp.ikey) return;
            if (dst != s.mtp.kv) continue;
            const size_t n = len / mk::kKvRow;
            uint8_t* first = static_cast<uint8_t*>(src);
            auto* slot = s.mtp_cache + size_t(lane) * live_bytes;
            if (n < ring) vjhsa::check(hsa_amd_memory_fill(slot, 0, live_bytes / 4), "draft import padding");
            for (size_t t = n > ring ? n - ring : 0; t < n;) {
                size_t off = t % ring, count = std::min(n - t, ring - off);
                sys.to_device(slot + off * mk::kKvRow, first + t * mk::kKvRow, count * mk::kKvRow);
                t += count;
            }
            return;
        }
        sys.to_device(dst, src, len);
    }
#endif
    vjhsa::System sys;
    Loader L;
    Rank r[R];
    Gates head{};
    uint32_t nblocks = vm::kBlocks, topk = mk::kAttnTopk, pos = 0, seq = 0, seq_p = 0, slow_rank = 1, gdp_heads[R] = {8, 8, 8};
    std::string dump;
    std::map<std::string, std::pair<size_t, std::vector<float>>> taps;  // name -> (width, rows)
    uint32_t M = 1;                                  // rows of the forward being recorded
    uint32_t cap = vm::kMtpDepth + 1, shortlist = 32768;
#ifdef M5N_ONCE
    bool once=false;
#endif
    bool fast_read=false;
    unsigned abl=0; uint64_t dense_bytes=0;
    bool use_mtp = false, vram_kernarg = true, ahead = true, merge = true, overlap = true, prequant = false, half = true, attn_down = true, burst4 = false, merge_m = true, cells = true, probe = false, fast_prefill = true;
    bool legacy = false;  // --legacy-kernels
    bool fast_opt = false, trunk = false, all_bf16 = true;  // --fast-m; recording forward(); every router is stored as bf16
    std::vector<uint32_t> draft_map;
    const Mat& screen_head(const Rank& s) const { return draft_map.empty() ? s.out : s.out_short; }
    bool screen = false, has_screen = false;                // --draft-screen: in use now, by any request
    // Peers read our payload and flags while the kernel still runs, so packet fences cannot order them: the kernel
    // does. System scope here only flushed the local L2 around every exchange (--ar-system restores it).
    bool ar_system = false, fence_all = false;
    bool recorded = false;                           // the next raw step is recorded, its token is not
    // Row flags need independent banks. A tagged activation word could otherwise look like a ready flag.
#ifdef M5N_INT8_ROWS
#if !defined(M5N_FUSED_ROWS) || !defined(M5N_PACKED)
#error INT8 row transport requires the packed and fused row kernels
#endif
    static constexpr bool int8_rows = true;
#else
    static constexpr bool int8_rows = false;
#endif
    // Keep latent row epochs disjoint from both the ordinary row exchange
    // and the 16-bit cells still used for smaller batches.
    static constexpr uint32_t row_layouts = kCompact ? vm::kLaneMaxRows - 8 : 0;
    static constexpr uint32_t cell_layouts = kLaneCellClasses + (int8_rows ? 2 : 1) * row_layouts;
    std::array<uint32_t, cell_layouts> used{}, used_done{};  // launches per exchange layout
    // --lanes N: the caches of a sparse layer hold N chats of ctx_rows rows each, the GDP rings exist once per chat. The
    // block's cache and ring pointers are those of `lane`; everything that serves one chat works on them unchanged.
    uint32_t lanes = 1, lane = 0, ctx_rows = kCtxCap;
#ifdef M5N_RADIX
    enum { exact, stride2, cross, coarse, stacked, original } index_mode=exact;
#endif
    bool lane_step = false;  // recording a step over several chats, rows as in lane_rows
    vm::LaneRows lane_rows{};
    bool replay = [] { const char* p = std::getenv("M5N_REPLAY"); return p && !std::strcmp(p,"1"); }();
    std::array<bool, vm::kLaneMaxLanes> replay_live{};
    std::array<uint32_t, vm::kLaneMaxLanes> replay_origin{};
    std::vector<vm::LaneRow> rec_rows;               // what the recorded step serves
    std::array<std::array<uint32_t*, vm::kLaneMaxRows>, R> lane_token{};
    std::array<uint64_t, vm::kLaneMaxRows + 1> lane_steps{};  // submitted steps by rows
    uint64_t steps_ahead = 0, steps_dropped = 0;     // steps that were recorded early, and recordings thrown away
    uint32_t seq_done = 0;                           // seq of the last submitted forward
    uint32_t* token_at[R] = {};
    std::vector<float> h_rows;  // dump, probe and finals only
    std::string finals;  // file that receives the final hidden state of every prompt row (raw f32), for scoring text
    void add_finals() {
        if (finals.empty()) return;
        std::ofstream f(finals, std::ios::binary | std::ios::app);
        f.write(reinterpret_cast<const char*>(h_rows.data()), std::streamsize(h_rows.size() * sizeof(float)));
        if (!f) die("cannot write " + finals);
    }
    uint32_t cur = 0;           // which Rank::hb holds the last forward

    template <class T>
    T* up(Rank& s, const std::vector<T>& v) {
        T* p = static_cast<T*>(s.q.alloc(v.size() * sizeof(T)));
        sys.to_device(p, v.data(), v.size() * sizeof(T));
        stop_if_asked();
        return p;
    }
    Mat mat(Rank& s, const Loader::Q8& m) { return {up(s, m.q), up(s, m.d), m.rows, m.cols}; }
    static float* f(Rank& s, size_t n) { return static_cast<float*>(s.q.alloc(n * 4)); }

    Gates gates(const std::string& n) {
        const auto v = L.f32(n);
        return {{v[0], v[1], v[2]}};
    }
    Write writes(const std::string& p) {
        const auto w = L.f32(p + "write.weight"), m = L.f32(p + "mix.weight");
        for (int i = 0; i < 9; ++i)
            if (i % 4 && m[i] != 0.0f) die(p + "mix is not diagonal");
        return {{m[0], m[4], m[8]}, {w[0], w[1], w[2]}};
    }

    void load_kernels(Rank& s, const std::string& dir) {
        std::map<std::string, hsa_executable_t> cache;
        auto K = [&](const char* mod, const char* name) { return s.q.load(dir + (kResident ? "/long20_" : "/") + mod + ".co", name, cache); };
        Kernels& k = s.k;
#ifdef M5N_WAVE_SPLIT
        constexpr const char* names[] = {"vj_m5n_wave_up10", "vj_m5n_wave_up_wide", "vj_m5n_wave_out20", "vj_m5n_wave_out30"};
        for (unsigned j = 0; j < 4; ++j) {
            s.split[j][0] = K(names[j], "wave64");
            s.split[j][1] = K(names[j], "merge64");
            if (j >= 2) s.split[j][2] = K(names[j], "norm64");
        }
        for (unsigned m = 8; m <= vm::kLaneMaxRows; ++m)
            s.direct[m] = K(("vj_m5n_reg" + std::to_string(m)).c_str(), "direct");
        s.ep = K("vj_m5n_reg8", "ep");
#ifdef M5N_PACKED
#ifdef M5N_INT8_ROWS
        s.row_mix = K("vj_m5n_row_mix_i8", "vj_m5n_row_mix_i8");
        s.latent_i8 = K("vj_m5n_latent_i8", "vj_m5n_latent_i8");
#else
        s.row_mix = K("vj_m5n_row_mix", "vj_m5n_row_mix");
#endif
        s.pick = K("rf8", "vj_m5n_pick");
        for (int v : {2, 3, 6, 7, 9, 10, 11, 30, 34, 38, 42}) {
            std::string mod = "b" + std::to_string(v);
            s.sp[v] = K(mod.c_str(), "tile2d");
            s.red[v] = K(mod.c_str(), "collapse");
        }
        for (int v : {5, 11, 17, 21, 23, 29, 34}) {
            std::string mod = "a" + std::to_string(v);
            s.sp[44 + v] = K(mod.c_str(), "tile2d");
            s.red[44 + v] = K(mod.c_str(), "collapse");
        }
        s.norm3072 = K("inln", "norm3072");
        s.recent = K("ring", "recent_ids");
        s.front = K("head8", "batch_front");
        s.pair = K("head8", "batch_pick");
        s.short_set = K("short", "short_set");
        s.packed32[0] = K("pr32", "vj_m5n_gemm_q8_32x32");
        s.packed32[1] = K("pr32", "vj_m5n_gemm_q8_32x32_crelu2_q8");
        s.packed32[2] = K("pr32", "vj_m5n_gemm_q8_32x32_splitq8");
        s.packed32[3] = K("pr32", "vj_m5n_gemm_q8_32x32_sk");
        s.packedwide[0] = K("prwide", "vj_m5n_gemm_q8_wide");
        s.packedwide[1] = K("prwide", "vj_m5n_gemm_q8_wide_sk");
        for (int i = 0; i < 2; ++i) {
            s.group[i] = K(i ? "rf8" : "rf4", "vj_m5n_group");
            s.xup[i] = K(i ? "vj_m5n_up8" : "vj_m5n_up4", "vj_m5n_compact_up");
            s.fuse8[i] = K(i ? "vj_m5n_down8" : "vj_m5n_down4", "vj_m5n_compact_down");
#ifdef M5N_INT8_ROWS
            s.row_down[i] = K(i ? "vj_m5n_i8down8" : "vj_m5n_i8down4", "vj_m5n_compact_down");
#elif defined(M5N_FUSED_ROWS)
            s.row_down[i] = K(i ? "vj_m5n_rowdown8" : "vj_m5n_rowdown4", "vj_m5n_compact_down");
#endif
        }
        s.grid[0] = K("vj_m5n_gridf8", "vj_m5n_grid");
        s.grid[1] = K("vj_m5n_gridf6", "vj_m5n_grid");
        s.grid[2] = K("vj_m5n_grid8", "vj_m5n_grid");
        s.grid[3] = K("vj_m5n_grid6", "vj_m5n_grid");
#endif
        s.pure5 = K("vj_m5n_wave_five", "pure5");
        s.norm_q = static_cast<int8_t*>(s.q.alloc(30 * 512));
        s.norm_d = f(s, 30 * 16);
        s.partial = f(s, 3072 * 30 * 2);
#endif
#ifdef M5N_TAGS
        s.q.stamp=K("vj_m5n_stamp","vj_kfd_stamp_realtime");
        s.q.ticks=(uint64_t*)s.q.alloc(16384);
#endif
        k.gemv = K("vj_gemv_q8_fused", "vj_gemv_q8_fused");
        k.gemm32 = K("vj_m5n_gemm_q8", "vj_m5n_gemm_q8_32x32");
        k.gemm32_crelu2_q8 = K("vj_m5n_gemm_q8", "vj_m5n_gemm_q8_32x32_crelu2_q8");
        k.gemm32_splitq8 = K("vj_m5n_gemm_q8", "vj_m5n_gemm_q8_32x32_splitq8");
        k.gemm32_l2 = K("vj_m5n_gemm_q8", "vj_m5n_gemm_q8_32x32_l2");
        k.gemm32_crelu2_q8_l2 = K("vj_m5n_gemm_q8", "vj_m5n_gemm_q8_32x32_crelu2_q8_l2");
        k.gemm32_splitq8_l2 = K("vj_m5n_gemm_q8", "vj_m5n_gemm_q8_32x32_splitq8_l2");
        k.gemm32_sk = K("vj_m5n_gemm_q8", "vj_m5n_gemm_q8_32x32_sk");
        k.gemm32_sk_l2 = K("vj_m5n_gemm_q8", "vj_m5n_gemm_q8_32x32_sk_l2");
        k.sk_reduce_fp32 = K("vj_m5n_gemm_q8", "vj_m5n_sk_reduce_fp32");
        k.sk_reduce_crelu2_q8 = K("vj_m5n_gemm_q8", "vj_m5n_sk_reduce_crelu2_q8");
        k.sk_reduce_splitq8 = K("vj_m5n_gemm_q8", "vj_m5n_sk_reduce_splitq8");
        k.router_gemm_bf16 = K("vj_m5n_gemm_q8", "vj_m5n_router_gemm_bf16_sk4");
        k.router_gemm_f32 = K("vj_m5n_gemm_q8", "vj_m5n_router_gemm_f32_sk4");
        if (replay && lanes > 1) k.gdp_replay = K("vj_m5n_gdp_replay","vj_m5n_gdp_replay");
        k.gdp_gates_v2 = K("vj_m5n_gdp_prefill", "vj_m5n_gdp_gates_v2");
        k.gdp_prep_fast = K("vj_m5n_gdp_prefill", "vj_m5n_gdp_prep_fast");
        k.gdp_recur16 = K("vj_m5n_gdp_prefill", "vj_m5n_gdp_recur16");
        k.gdp_finish_q8 = K("vj_m5n_gdp_prefill", "vj_m5n_gdp_finish_q8");
        k.ar_recv_writemix_q8 = K("vj_m5n_ar_prefill", "vj_m5n_ar_recv_writemix_q8");
        k.ar_recv_latnorm_q8 = K("vj_m5n_ar_prefill", "vj_m5n_ar_recv_latnorm_q8");
        k.ar_rsag_writemix_q8 = K("vj_m5n_ar_prefill", "vj_m5n_ar_rsag_writemix_q8");
        k.router_plan_fast = K("vj_m5n_moe_prefill", "vj_m5n_router_plan_fast");
        k.moe_up_p01_push = K(kCompact ? "vj_m5n_xpup" : "vj_m5n_moe_prefill", "vj_m5n_moe_up_p01_push");
        k.moe_up_b2 = K(kCompact ? "vj_m5n_xpup" : "vj_m5n_moe_prefill", "vj_m5n_moe_up_b2");
        k.moe_down_p01 = K(kCompact ? "vj_m5n_xpdn" : "vj_m5n_moe_prefill", "vj_m5n_moe_down_p01");
        k.moe_down_b2 = K(kCompact ? "vj_m5n_xpdn" : "vj_m5n_moe_prefill", "vj_m5n_moe_down_b2");
        k.moe_reduce_push_f16 = K("vj_m5n_moe_prefill", "vj_m5n_moe_reduce_push_f16");
        k.idx_score_batch = K("vj_m5n_attn_prefill", "vj_m5n_idx_score_batch");
        k.attn_chunk_fast = K("vj_m5n_attn_prefill", "vj_m5n_attn_chunk_fast");
        k.attn_merge_q8 = K("vj_m5n_attn_prefill", "vj_m5n_attn_merge_q8");
        k.mtp_prep_q8 = K("vj_m5n_attn_prefill", "vj_m5n_mtp_prep_q8");
        k.mtp_norm_q8 = K("vj_m5n_attn_prefill", "vj_m5n_mtp_norm_q8");
        k.sattn_prep_kvik = K("vj_m5n_attn_prefill", "vj_m5n_sattn_prep_kvik");
        k.embed_batch = K("vj_m5n_prefill_glue", "vj_m5n_embed_batch");
        k.write_mix_q8 = K("vj_m5n_prefill_glue", "vj_m5n_write_mix_q8");
        k.layernorm_q8 = K("vj_m5n_prefill_attn_moe", "vj_m5n_layernorm_q8");
        k.sattn_prep_qkvik = K("vj_m5n_prefill_attn_moe", "vj_m5n_sattn_prep_qkvik");
        k.idx_prep_q = K("vj_m5n_prefill_attn_moe", "vj_m5n_idx_prep_q");
        k.router_sk4 = K("vj_m5n_prefill_attn_moe", "vj_m5n_router_topk_sk4");
        if (legacy) {  // the unmerged GDP path: comparison only, not part of a release build (its kernels fail the gates)
            k.gdp = K("vj_m5n_gdp", "vj_m5n_gdp_step4");
            k.gdp_prep = K("vj_m5n_gdp", "vj_m5n_gdp_prep");
            k.gdp_recur = K("vj_m5n_gdp", "vj_m5n_gdp_recur");
            k.gdp_finish = K("vj_m5n_gdp", "vj_m5n_gdp_finish");
        }
        k.gemv_act = K("vj_gemv_q8_fused", "vj_gemv_q8_fused_act");
        k.fmv_bf16 = K("vj_m5n_glue", "vj_m5n_fmv_bf16");
        k.stage1 = K("vj_m5n_stage1", "vj_m5n_stage1");
        k.stage2 = K("vj_m5n_stage2", "vj_m5n_stage2");
        k.ar_mix = K("vj_m5n_ar_mix", "vj_m5n_ar_mix");
        k.down_mix = K("vj_m5n_overlap", "vj_m5n_down_mix");
        k.up_lat = K("vj_m5n_overlap", "vj_m5n_up_lat");
        k.gemv_set_m = K("vj_m5n_multi", "vj_m5n_gemv_set_m");
        k.gemv_set_m_f32 = K("vj_m5n_multi", "vj_m5n_gemv_set_m_f32");
        k.mtp_front = K("vj_m5n_mtp", "vj_m5n_mtp_front");
        k.stage1_m = K("vj_m5n_multi", "vj_m5n_stage1_m");
        k.stage2_m = K("vj_m5n_multi2", "vj_m5n_stage2_m");
        k.ar_mix_m = K("vj_m5n_multi2", "vj_m5n_ar_mix_m");
        k.gemv_set4 = K("vj_m5n_set4", "vj_m5n_gemv_set");
        k.attn_down = K("vj_m5n_attn_down", "vj_m5n_attn_down");
        k.gemv_set_f32 = K("vj_m5n_set", "vj_m5n_gemv_set_f32");
        k.gemv_set = K("vj_m5n_set", "vj_m5n_gemv_set");
        k.gemv_hnorm = K("vj_gemv_q8_fused", "vj_gemv_q8_fused_hnorm");
        k.mix = K("vj_m5n_glue", "vj_m5n_write_mix");
        k.embed = K("vj_m5n_glue", "vj_m5n_embed");
        k.argmax_part = K("vj_m5n_glue", "vj_m5n_argmax_part");
        k.argmax_final = K("vj_m5n_glue", "vj_m5n_argmax_final");
        k.allreduce = K("vj_m5n_glue", "vj_m5n_allreduce");
        k.act = K("vj_m5n_glue", "vj_m5n_act");
        k.fmv = K("vj_m5n_glue", "vj_m5n_fmv");
        k.layernorm = K("vj_m5n_attn", "vj_m5n_layernorm");
        k.kv_append = K("vj_m5n_attn", "vj_m5n_kv_append");
        k.attn_q = K("vj_m5n_attn", "vj_m5n_attn_q");
        k.idx_prep = K("vj_m5n_attn", "vj_m5n_idx_prep");
        k.idx_score = K("vj_m5n_attn", "vj_m5n_idx_score");
        k.idx_select = K("vj_m5n_attn", "vj_m5n_idx_select");
        k.attn_chunk = K("vj_m5n_attn", "vj_m5n_attn_chunk");
#ifdef M5N_PACKED
        k.attn_chunk.group += vm::kLaneChunkLds;
#endif
        k.attn_merge = K("vj_m5n_attn", "vj_m5n_attn_merge");
        k.quant = K("vj_m5n_moe", "vj_m5n_quant");
        k.router = K("vj_m5n_moe", "vj_m5n_router_topk");
        k.plan = K("vj_m5n_moe", "vj_m5n_router_plan");
        k.up = K(kCompact ? "vj_m5n_xone" : "vj_m5n_moe", "vj_m5n_moe_up");
        k.down = K(kCompact ? "vj_m5n_xone" : "vj_m5n_moe", "vj_m5n_moe_down");
        k.reduce_allreduce = K("vj_m5n_moe", "vj_m5n_reduce_allreduce");
        k.reduce = K("vj_m5n_moe", "vj_m5n_moe_reduce");
        k.norm = K("vj_m5n_moe", "vj_m5n_moe_norm");
#ifdef M5N_ONCE
        k.gemv_fast[10]=K("vj_m5n_once10","vj_m5n_once10");
#endif
        k.gemv_fast[2] = K("vj_m5n_gemv_m", "vj_m5n_gemv_set_fast_m2");
        k.gemv_fast[3] = K("vj_m5n_gemv_m", "vj_m5n_gemv_set_fast_m3");
        k.gemv_fast[4] = K("vj_m5n_gemv_m", "vj_m5n_gemv_set_fast_m4");
        k.stage1_fast = K("vj_m5n_stage1_m", "vj_m5n_stage1_fast_m");
        k.stage2_fast[0] = K("vj_m5n_overlap_m", "vj_m5n_stage2_fast_m2");
        k.stage2_fast[1] = K("vj_m5n_overlap_m", "vj_m5n_stage2_fast_m4");
        k.down_mix_fast = K("vj_m5n_overlap_m", "vj_m5n_down_mix_fast_m");
        k.up_lat_fast[0] = K("vj_m5n_overlap_m2", "vj_m5n_up_lat_fast_m2");
        k.up_lat_fast[1] = K("vj_m5n_overlap_m2", "vj_m5n_up_lat_fast_m4");
        k.ar_mix_fast = K("vj_m5n_overlap_m", "vj_m5n_ar_mix_fast_m");
        if (opt.router_quick) k.stage1_lanes_quick = K("vj_m5n_wide", "vj_m5n_stage1_lanes_quick");
        if (opt.router_quick1) k.stage1_quick1 = K("vj_m5n_stage1_quick", "vj_m5n_stage1_quick");
        if (opt.pre_gemm) k.gemm32_wide = K("vj_m5n_gemm_q8_wide", "vj_m5n_gemm_q8_wide"), k.gemm32_wide_sk = K("vj_m5n_gemm_q8_wide", "vj_m5n_gemm_q8_wide_sk");
        if (opt.pre_router_gemm) k.router_gemm_wide = K("vj_m5n_gemm_q8_wide", "vj_m5n_router_gemm_wide");
        if (opt.up_wide1) k.up_lat_wide1 = K("vj_m5n_up_wide1", "vj_m5n_up_lat_wide_m1");
        if (opt.up_wide) k.up_lat_wide = K("vj_m5n_wide", "vj_m5n_up_lat_wide_m4");
        k.write_mix_fast = K("vj_m5n_overlap_m", "vj_m5n_write_mix_fast_m");
        k.attn_merge_fast = K("vj_m5n_overlap_m", "vj_m5n_attn_merge_q8");
        if (lanes > 1) {
            k.gemv_fast[5] = k.gemv_fast[6] = K("vj_m5n_gemv_m8", "vj_m5n_gemv_set_fast_m6");
            k.gemv_fast[7] = k.gemv_fast[8] = K("vj_m5n_gemv_m8", "vj_m5n_gemv_set_fast_m8");
#ifdef M5N_TEN
            const auto large = [&](int part, const char* name) {
                const auto mod = "vj_m5n_r" + std::to_string(vm::kLaneMaxRows) + "_" + std::to_string(part);
                return K(mod.c_str(), name);
            };
            k.stage1_lanes = large(1, "vj_m5n_stage1_lanes_large");
            k.recur_lanes = large(1, "vj_m5n_recur_lanes_large");
            k.stage2_lanes[0] = large(2, "vj_m5n_stage2_lanes_large");
            k.idx_score_lanes = large(3, "vj_m5n_idx_score_lanes");
            k.idx_select_lanes = large(3, "vj_m5n_idx_select_lanes");
#ifdef M5N_RADIX
            k.block_score=large(7,"vj_m5n_block_score");
#ifdef M5N_PACKED_SCORE
            k.packed_score[0]=K("vj_m5n_packed_score_coarse","vj_m5n_packed_score");
            k.packed_score[1]=K("vj_m5n_packed_score_fine","vj_m5n_packed_score");
#endif
#ifdef M5N_STACKED_SELECT
            k.stacked_select=K("vj_m5n_stacked_select","vj_m5n_stacked_select");
#endif
            k.block_remap=large(7,"vj_m5n_block_remap");
            k.radix_slab=large(6,"vj_m5n_radix_slab");
            k.radix_merge=large(6,"vj_m5n_radix_merge");
#endif
            k.attn_chunk_lanes = large(4, "vj_m5n_attn_chunk_lanes");
#ifdef M5N_FULL_CHUNK
            k.full_chunk = K("vj_m5n_full_chunk", "vj_m5n_full_chunk");
#endif
            k.attn_merge_lanes = large(5, "vj_m5n_attn_merge_lanes");
#else
            k.stage1_lanes = K("vj_m5n_lanes", "vj_m5n_stage1_lanes");
            if (opt.up_wide8) k.up_lat_wide8[0] = K("vj_m5n_rows8", "vj_m5n_up_lat_wide_m6"), k.up_lat_wide8[1] = K("vj_m5n_rows8", "vj_m5n_up_lat_wide_m8");
            if (opt.router_split) {
                static const char* const split[4] = {"vj_m5n_gemv_set_split_m5", "vj_m5n_gemv_set_split_m6", "vj_m5n_gemv_set_split_m7", "vj_m5n_gemv_set_split_m8"};
                for (uint32_t i = 0; i < 4; ++i) k.gemv_split[i] = K("vj_m5n_split8", split[i]);
                k.stage1_split = K("vj_m5n_split8", "vj_m5n_stage1_lanes_split");
            }
            k.stage2_lanes[0] = K("vj_m5n_lanes2", "vj_m5n_stage2_lanes_m4");
            k.stage2_lanes[1] = K("vj_m5n_lanes2", "vj_m5n_stage2_lanes_m8");
            k.up_lat_lanes = K("vj_m5n_lanes", "vj_m5n_up_lat_fast_m8");
            k.idx_score_lanes = K("vj_m5n_lanes", "vj_m5n_idx_score_lanes");
            k.idx_select_lanes = K("vj_m5n_lanes", "vj_m5n_idx_select_lanes");
            k.attn_chunk_lanes = K("vj_m5n_lanes", "vj_m5n_attn_chunk_lanes");
            k.attn_merge_lanes = K("vj_m5n_lanes", "vj_m5n_attn_merge_lanes");
#endif
        }
        k.state_copy = K("vj_m5n_cache", "vj_m5n_state_copy");
        k.page_copy = K("vj_m5n_cache", "vj_m5n_page_copy");
        k.draft_pack = K("vj_m5n_draft_head", "vj_m5n_draft_pack_1bit");
        k.draft_screen = K("vj_m5n_draft_head", "vj_m5n_draft_1bit_screen");
        k.draft_rerank = K("vj_m5n_draft_head", "vj_m5n_draft_rerank_q8");
        k.draft_top2 = K("vj_m5n_draft_head", "vj_m5n_draft_cand_top2");
    }

    void load(const std::string& gguf, const std::string& kdir, const std::vector<int>& devs, bool profile,
              const std::string& overlay) {
        L.open(gguf);
        if (!overlay.empty()) {
            try { L.adapter.open(L.g, overlay); }
            catch (const std::exception& e) { die(std::string("Nano rsLoRA: ") + e.what()); }
        }
        sys.init();
        for (uint32_t k = 0; k < R; ++k) {
            Rank& s = r[k];
            s.q.vram_kernarg = vram_kernarg;
            s.q.fence_all = fence_all;
            s.q.create(sys, uint32_t(devs[k]));
#ifdef M5N_PACKED
            s.tmp = f(s, 30u * 4 * 87392);

#endif
            s.q.profile = profile;
            load_kernels(s, kdir);
            s.blocks.resize(nblocks);
        }
        // Consume each block on every rank before the file cache evicts it.
        for (uint32_t i=0;i<nblocks;++i) for(uint32_t k=0;k<R;++k) {
            L.rank=k;
            load_block(r[k],r[k].blocks[i],i);
        }
        for (uint32_t k=0;k<R;++k) {
            Rank& s=r[k];
            L.rank=k;
#ifdef M5N_RADIX
            unsigned ordinal=0;
            for(auto& block:s.blocks) if(block.mixer!='G'){
                block.reuse_previous=ordinal++%2;
                block.prior_indices=static_cast<uint32_t*>(s.q.alloc(vm::kLaneMaxRows*mk::kAttnTopk*4));
            }
#endif
            auto vocab = L.q8("output.weight");
            if (vocab.rows > 87392 || vocab.cols != D) die("head shards");
            s.out = upload_q8(s, vocab, kCompact && !draft_map.empty());
            s.embd = mat(s, L.q8("token_embd.weight"));
            s.head_norm = up(s, L.f32("output_norm.weight"));
            const size_t C = cap, items = mk::item_capacity(cap);
            s.S = f(s, C * 3 * D);
            if (cap >= kPrefillMinM) {
                s.xq = static_cast<int8_t*>(s.q.alloc(size_t(Rank::kXSlots) * C * vm::kDenseHidden));
                s.xs = f(s, size_t(Rank::kXSlots) * C * (vm::kDenseHidden / 32));
                s.phq = static_cast<int8_t*>(s.q.alloc(C * D));
                s.phs = f(s, C * (D / 32));
                s.pscq = static_cast<int8_t*>(s.q.alloc(C * D));
                s.pscs = f(s, C * (D / 32));
                s.ph2q = static_cast<int8_t*>(s.q.alloc(C * D));
                s.ph2s = f(s, C * (D / 32));
                s.hidq = static_cast<int8_t*>(s.q.alloc(C * vm::kDenseHidden));
                s.hids = f(s, C * (vm::kDenseHidden / 32));
                s.mixq = static_cast<int8_t*>(s.q.alloc(C * 16 * 256));
                s.mixs = f(s, C * 16 * 8);
                s.xnq = static_cast<int8_t*>(s.q.alloc(C * D));
                s.xns = f(s, C * (D / 32));
                s.qkvik_out = f(s, C * (kMaxAttnHeads * mk::kHeadDim + 640));
                s.gdp_ab = f(s, C * 8 * 4);
                s.lg_part = f(s, 4 * C * vm::kExpertCount);
                s.sk_part = f(s, C * 12288u);
                s.ar_inbox = s.q.alloc_uncached(size_t(vm::kPArBanks) * vm::kPArRanks * vm::kPArCapU4 * 16u);
                s.ar_flags = static_cast<uint32_t*>(s.q.alloc_uncached(size_t(vm::kPArBanks) * vm::kPArRanks * vm::kPArMaxTiles * 64u));
                const size_t pitems_cap = vm::prefill_item_capacity(cap);
                const size_t pslots = size_t(mk::kTopK) * C;
                s.pitems = static_cast<vm::PrefillItem*>(s.q.alloc(pitems_cap * sizeof(vm::PrefillItem)));
                s.pmeta = static_cast<uint32_t*>(s.q.alloc(8u * sizeof(uint32_t)));
                s.pmh = static_cast<int8_t*>(s.q.alloc(pslots * kMaxHs));
                s.phsc = f(s, pslots * (kMaxHs / 32u));
                s.pmpart = f(s, pslots * vm::kLatentDim);
            }
            s.h = f(s, C * D);
            s.h2 = f(s, C * D);
            s.sc = f(s, C * D);
            for (uint8_t** q : {&s.hq, &s.h2q, &s.scq, &s.headq}) *q = static_cast<uint8_t*>(s.q.alloc(size_t(fast_rows()) * kQ8Row));
            s.fxq = static_cast<int8_t*>(s.q.alloc(size_t(fast_rows()) * vm::kDenseHidden));
            s.fxd = f(s, size_t(fast_rows()) * (vm::kDenseHidden / 32));
            s.proj = f(s, C * 8 * 768);
            s.mixv = f(s, C * 8 * 64);
            s.rec = f(s, C * 8 * vm::kGdpRecElems);
            s.u = f(s, C * (D + vm::kLatentDim));
            s.part = f(s, C * D);
            s.latup = f(s, C * D);
            s.latn = f(s, C * vm::kLatentDim);
            s.hid = f(s, C * vm::kDenseHidden);
            s.hid2 = f(s, C * vm::kDenseHidden);
            s.logits = f(s, size_t(std::max<uint32_t>(vm::kMtpDepth + 1, fast_rows())) * vm::kVocabSplit[0]);
            s.q_att = f(s, C * 16 * 256);
            s.kf = f(s, C * mk::kHeadDim);
            s.vf = f(s, C * mk::kHeadDim);
            s.ikf = f(s, C * mk::kIdxDim);
            s.ikn = f(s, C * mk::kIdxDim);
            s.xn = f(s, C * D);
            s.iqf = f(s, C * mk::kIdxHeads * mk::kIdxDim);
            s.wp = f(s, C * mk::kIdxHeads);
            s.iw = f(s, C * mk::kIdxHeads);
#ifdef M5N_RADIX
            s.score = f(s, C * (ctx_rows + 16896));
#else
            s.score = f(s, C * ctx_rows);
#endif
            s.sel = static_cast<uint32_t*>(s.q.alloc(C * mk::kAttnTopk * 4));
            s.apart = f(s, C * kAttnMaxChunk * kMaxAttnHeads * mk::kHeadDim);
            s.astat = f(s, C * kAttnMaxChunk * kMaxAttnHeads * 2);
            s.qrow = static_cast<uint8_t*>(s.q.alloc(C * kMaxAttnHeads * mk::kQRow));
            s.iqrow = static_cast<uint8_t*>(s.q.alloc(C * mk::kIdxHeads * mk::kIqueryRow));
            s.o_att = f(s, C * 16 * 256);
            s.lg = f(s, C * vm::kExpertCount);
            s.z = f(s, C * vm::kLatentDim);
            s.zs = f(s, C * vm::kLatentDim / 32);
            s.zq = static_cast<int8_t*>(s.q.alloc(C * vm::kLatentDim));
            s.rw = f(s, C * 10);
            s.ids = static_cast<int32_t*>(s.q.alloc(C * 40));
            s.items = static_cast<mk::Item*>(s.q.alloc(items * sizeof(mk::Item)));
            s.tokref = static_cast<uint32_t*>(s.q.alloc(C * 40));
            s.nitems = static_cast<uint32_t*>(s.q.alloc(4));
            s.mh = static_cast<int8_t*>(s.q.alloc(items * 4 * kMaxHs));
            s.hsc = f(s, items * 4 * kMaxHs / 32);
            s.mpart = f(s, items * 4 * kChunk * vm::kLatentDim);
            s.top = static_cast<uint32_t*>(s.q.alloc(size_t(vm::kLaneMaxRows) * vm::kArgmaxParts * 8));
            // written by the other cards: uncached, or polls and reads hit stale lines in the local L2
            cell_bytes = size_t(lanes > 1 ? cell_layouts : vm::kCellClasses) * 2 * R * kExchangeTiles * 1024 * 8;
            s.cells = static_cast<uint64_t*>(s.q.alloc_uncached(cell_bytes));
            s.inbox = static_cast<float*>(s.q.alloc_uncached(size_t(2) * vm::kArRanks * vm::kArCap * 4));
            s.flags = static_cast<uint32_t*>(s.q.alloc_uncached(size_t(vm::kArRanks) * vm::kArChunks * 64));
            s.result = static_cast<uint32_t*>(sys.host_alloc(8 * vm::kLaneMaxRows));
            s.status = static_cast<uint32_t*>(sys.host_alloc(64));
            s.routed = static_cast<uint32_t*>(s.q.alloc(64));
            if (use_mtp) {
                load_mtp(s);
                for (auto& h : s.hb) h = f(s, size_t(cap) * D);
                s.hzero = up(s, std::vector<float>(D, 0.0f));
                s.prev = s.hzero;
                if (lanes > 1) s.lane_h = f(s, size_t(lanes) * D);
            }
            if (has_screen) {
                s.wbits = static_cast<uint32_t*>(s.q.alloc(size_t(screen_head(s).rows) * (D / 8)));
                s.wscale = static_cast<uint16_t*>(s.q.alloc(size_t(screen_head(s).rows) * (D / 128) * 2));
                const size_t n = lanes > 1 ? kDraftLanes : 1;
                s.cand = static_cast<uint32_t*>(s.q.alloc(n * vm::kDraftCands * 4));
                s.cand_lg = f(s, n * vm::kDraftCands);
            }
            std::fprintf(stderr, "rank %u on device %d: %.2f GiB allocated\n", k, devs[k], s.q.bytes / 1073741824.0);
        }
        // Detect narrowest PCIe uplink rank dynamically for asymmetric 50/0/50 RS+AG.
        uint32_t min_w = 100u;
        slow_rank = 1u;
        for (uint32_t k = 0; k < R; ++k) {
            const uint32_t w = sys.pcie_min_width(uint32_t(devs[k]));
            if (w < min_w) { min_w = w; slow_rank = k; }
        }
        L.rank = 0;
        head = gates("hc_head_read.weight");
        for (const auto& s : r) {
            for (const Block& b : s.blocks) all_bf16 &= b.ffn != 'E' || b.gate_bf16;
            if (lanes > 1 && use_mtp) all_bf16 &= s.mtp.gate_bf16;
        }
        if (has_screen) {
            stay_cool();
            for (auto& s : r) s.q.dispatch(s.k.draft_pack, vm::DraftPackKA{screen_head(s).q, screen_head(s).d, s.wbits, s.wscale, screen_head(s).rows}, true, screen_head(s).rows);
            flush();
        }
    }

    // Transpose one 32-output strip at a time in the loader's staging buffer.
    // Output slices keep their usual byte offset. There is only one device copy.
    Mat upload_q8(Rank& s, Loader::Q8& w, bool packed) {
        if (!packed) return mat(s, w);
        const unsigned K = w.cols;
        if (!K || K > 4096 || K % 32 || w.rows % 32 || w.q.size() != size_t(w.rows) * K ||
            w.d.size() != w.q.size() / 32)
            die("unpackable Q8 matrix");
        std::vector<int8_t> codes(32 * K);
        std::vector<uint16_t> scales(K);
        for (unsigned base = 0; base < w.rows; base += 32) {
            auto* q = w.q.data() + size_t(base) * K;
            auto* d = w.d.data() + size_t(base) * (K / 32);
            for (unsigned n = 0; n < 32; n++) {
                for (unsigned j = 0; j < K / 16; j++)
                    memcpy(&codes[16 * (j * 32 + n)], q + n * K + 16 * j, 16);
                for (unsigned j = 0; j < K / 32; j++)
                    scales[j * 32 + n] = d[n * (K / 32) + j];
            }
            memcpy(q, codes.data(), 32 * K);
            memcpy(d, scales.data(), 2 * K);
        }
        auto a = mat(s, w);
        a.packed = true;
        return a;
    }
    static Mat row_slice(const Mat& m, uint32_t r0, uint32_t rows) {
        if (m.packed && (r0 % 32 || rows % 32)) die("misaligned Q8 slice");
        return {m.q + size_t(r0) * m.cols, m.d + size_t(r0) * (m.cols / 32u), rows, m.cols, m.packed};
    }
    Mat concat_rows(Rank& s, const std::vector<Loader::Q8>& parts, bool packed) {
        uint32_t rows = 0, cols = parts[0].cols;
        for (const auto& p : parts) rows += p.rows;
        Loader::Q8 out;
        out.rows = rows; out.cols = cols;
        out.q.reserve(size_t(rows) * cols);
        out.d.reserve(size_t(rows) * (cols / 32u));
        for (const auto& p : parts) {
            out.q.insert(out.q.end(), p.q.begin(), p.q.end());
            out.d.insert(out.d.end(), p.d.begin(), p.d.end());
        }
        return upload_q8(s, out, packed);
    }

    void load_block(Rank& s, Block& b, uint32_t i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const bool proj = kCompact && i != vm::kMtpBlock;
        auto Q = [&](const std::string& n) {
            auto weights = L.q8(p + n);
            const bool packed =
                proj && (n == "ffn_up.weight" || n == "ffn_up_shexp.weight" || n == "ffn_down.weight" ||
                         n == "ffn_latent_down.weight" || n == "attn_output.weight" || n == "indexer.attn_q_b.weight");
            return upload_q8(s, weights, packed);
        };
        auto F = [&](const std::string& n) { return up(s, L.f32(p + n)); };
        const bool mtp = i == vm::kMtpBlock;
        const Gates first{{1.0f, 0.0f, 0.0f}};
        const Write add{{1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f}};
        b.mixer = mtp ? 'A' : vm::kMixers[i];
        b.ffn = mtp ? 'E' : vm::kFfns[i];
        b.attn_norm = F("attn_norm.weight");
        b.attn_read = mtp ? first : gates(p + "hc_attn_read.weight");
        b.attn_write = mtp ? add : writes(p + "hc_attn_");
        if (b.mixer == 'G') {
            const uint32_t nh = gdp_heads[L.rank];
            const auto mq = L.q8(p + "attn_q.weight"), mk_ = L.q8(p + "attn_k.weight"),
                       mv_ = L.q8(p + "attn_v.weight"), mog = L.q8(p + "attn_gate.weight");
            b.qkvo = concat_rows(s, {mq, mk_, mv_, mog}, proj);
            b.q = row_slice(b.qkvo, 0, mq.rows);
            b.k = row_slice(b.qkvo, mq.rows, mk_.rows);
            b.v = row_slice(b.qkvo, mq.rows + mk_.rows, mv_.rows);
            b.og = row_slice(b.qkvo, mq.rows + mk_.rows + mv_.rows, mog.rows);
            b.o = Q("attn_output.weight");
            vm::GdpKA& a = b.gdp;
            const auto alpha = L.q8(p + "ssm_alpha.weight"), beta = L.q8(p + "ssm_beta.weight");
            auto u64 = [](const void* x) { return reinterpret_cast<uint64_t>(x); };
            a.w_decay = u64(up(s, alpha.q));
            a.w_decay_d = u64(up(s, alpha.d));
            a.w_beta = u64(up(s, beta.q));
            a.w_beta_d = u64(up(s, beta.d));
            a.dt_bias = u64(F("ssm_dt.bias"));
            a.neg_exp_a = u64(F("ssm_a.weight"));
            a.conv_w = u64(F("ssm_conv1d.weight"));
            a.o_norm = u64(F("ssm_norm.weight"));
            a.conv_ring = u64(f(s, lanes * size_t(8) * nh * 704));
            a.s_ring = u64(f(s, lanes * size_t(8) * nh * 64 * 128));
            a.nh = nh;
            a.dim = D;
            a.proj_stride = nh * 768;
            a.x_stride = D;
            a.out_stride = nh * 64;
        } else {
            const auto mq = L.q8(p + "attn_q.weight"), mk_ = L.q8(p + "attn_k.weight"),
                       mv_ = L.q8(p + "attn_v.weight"), mik = L.q8(p + "indexer.attn_k.weight");
            b.qkvik = concat_rows(s, {mq, mk_, mv_, mik}, proj);
            b.q = row_slice(b.qkvik, 0, mq.rows);
            b.k = row_slice(b.qkvik, mq.rows, mk_.rows);
            b.v = row_slice(b.qkvik, mq.rows + mk_.rows, mv_.rows);
            b.idx_k = row_slice(b.qkvik, mq.rows + mk_.rows + mv_.rows, mik.rows);
            b.kvik = row_slice(b.qkvik, mq.rows, mk_.rows + mv_.rows + mik.rows);
            b.o = Q("attn_output.weight");
            b.idx_q = Q("indexer.attn_q_b.weight");
            b.idx_proj = F("indexer.proj.weight");
            b.qn_w = F("indexer.q_norm.weight");
            b.qn_b = F("indexer.q_norm.bias");
            b.kn_w = F("indexer.k_norm.weight");
            b.kn_b = F("indexer.k_norm.bias");
#ifdef M5N_COW
            b.kv=s.q.archive(mk::kKvRow,lanes);
            b.ikey=s.q.archive(mk::kIkeyRow,lanes);
#else
#ifdef M5N_PACKED
            size_t rows = mtp ? size_t(pitch) * lanes : kCtxCap;
            if (mtp) {
                s.mtp_cache = static_cast<uint8_t*>(s.q.alloc(size_t(lanes + 1) * live_bytes));
                s.zeros = static_cast<uint8_t*>(s.q.alloc(live_bytes));
                vjhsa::check(hsa_amd_memory_fill(s.zeros, 0, live_bytes / 4), "draft zero buffer");
            }
            b.kv = static_cast<uint8_t*>(s.q.alloc(rows * mk::kKvRow));
            b.ikey = static_cast<uint8_t*>(s.q.alloc(rows * mk::kIkeyRow));
#else
            b.kv = static_cast<uint8_t*>(s.q.alloc(size_t(kCtxCap) * mk::kKvRow));
            b.ikey = static_cast<uint8_t*>(s.q.alloc(size_t(kCtxCap) * mk::kIkeyRow));
#endif
#endif
        }
        if (b.ffn == '.') return;
        b.ffn_norm = F("ffn_norm.weight");
        b.ffn_read = mtp ? first : gates(p + "hc_ffn_read.weight");
        b.ffn_write = mtp ? add : writes(p + "hc_ffn_");
        if (b.ffn == 'D') {
            b.up = Q("ffn_up.weight");
            b.down = Q("ffn_down.weight");
            return;
        }
        b.moe_read = mtp ? first : gates(p + "hc_moe_read.weight");
        b.pre_exp_norm = F("ffn_pre_exp_norm.weight");
        b.routed_norm = F("ffn_routed_norm.weight");
        {  // router: published as fp32 but stored values are bf16; half the bytes, same numbers
            const auto g = L.f32(p + "ffn_gate_inp.weight");
            std::vector<uint32_t> bits(g.size());
            std::memcpy(bits.data(), g.data(), g.size() * 4);
            b.gate_bf16 = std::all_of(bits.begin(), bits.end(), [](uint32_t v) { return !(v & 0xFFFFu); });
            if (b.gate_bf16) {
                std::vector<uint16_t> h(bits.size());
                for (size_t j = 0; j < h.size(); ++j) h[j] = uint16_t(bits[j] >> 16);
                b.gate = reinterpret_cast<float*>(up(s, h));
            } else {
                b.gate = up(s, g);
            }
        }
        b.bias = F("exp_probs_b.bias");
        b.up = Q("ffn_up_shexp.weight");
        const Loader::Q8 down = L.q8(p + "ffn_down_shexp.weight"), lat = L.q8(p + "ffn_latent_up.weight");

        {
            Loader::Q8 m;
            m.rows = D, m.cols = down.cols + kLatShare;
            const size_t at = size_t(L.rank) * kLatShare;
            for (size_t row = 0; row < D; ++row) {
                const auto add = [&](const Loader::Q8& x, size_t c, size_t n) {
                    m.q.insert(m.q.end(), &x.q[row * x.cols + c], &x.q[row * x.cols + c] + n);
                    m.d.insert(m.d.end(), &x.d[row * (x.cols / 32) + c / 32], &x.d[row * (x.cols / 32) + c / 32] + n / 32);
                };
                add(down, 0, down.cols);
                add(lat, at, kLatShare);
            }
            b.down_lat = upload_q8(s, m, proj);
        }
        b.lat_down = Q("ffn_latent_down.weight");
        b.hs = vm::kExpertHiddenSplit[L.rank];
        const uint64_t rec = uint64_t(b.hs) * vm::kLatentDim / 2 + ((uint64_t(b.hs) * vm::kLatentDim / 32 + 3) & ~3ull);
        b.stride = (rec + 255) / 256 * 256;
        for (int w = 0; w < 2; ++w) {
            const std::string n = p + (w ? "ffn_down_exps.weight" : "ffn_up_exps.weight");
            const uint8_t* src = L.data(n);
            std::vector<uint8_t> bank(b.stride * vm::kExpertCount);
            std::vector<std::thread> pool;  // conversion only; each thread owns its records
            for (uint32_t t = 0; t < 4; ++t)
                pool.emplace_back([&, t] {
                    for (uint32_t e = t; e < vm::kExpertCount; e += 4) L.expert(n, src, e, bank.data() + e * b.stride);
                });
            for (auto& th : pool) th.join();
            L.done(n, src);
            (w ? b.w2 : b.w1) = up(s, bank);
        }
    }

    // Rows the buffers of the multi-row steps hold.
    uint32_t fast_rows() const { return lanes > 1 ? vm::kLaneMaxRows : vm::kFastMaxM; }
    // Points every cache and ring at chat `to`. Launches that are already recorded keep their addresses.
#ifdef M5N_RADIX
    void coarse_scan(Rank& s,const Block& b,const vm::LaneRows& span){
        auto* block_ids=reinterpret_cast<uint32_t*>(s.score+M*32768);
#ifdef M5N_PACKED_SCORE
        bool packed=lane_step && span.m==M && M<=vm::kLaneMaxRows &&
                    span.runs && index_mode==stacked && topk==2048u;
        for(unsigned i=0;packed && i<span.runs;++i)
            packed=(span.run[i]>>8)>=1u && (span.run[i]>>8)<=3u;
#endif
        for(uint32_t fine=0;fine<2;++fine) {
            const uint32_t cols=fine?16384:32768;
            const vm::IdxScoreLanesKA query{{b.ikey,s.iqrow,s.iw,s.score,fine,cols},span};
#ifdef M5N_PACKED_SCORE
            if (packed) {
                unsigned split=fine?M5N_SCORE_FINE:M5N_SCORE_COARSE,keys=split==1?128u:64u;
                s.q.dispatch(s.k.packed_score[fine],query,true,fine?M:span.runs,cols/keys,1,keys*split);
            } else
#endif
                s.q.dispatch(s.k.block_score,query,true,M,cols/64,1,64);
            const mk::IdxSelectArgs arg{s.score,fine?s.sel:block_ids,cols-1,cols,topk};
#ifdef M5N_STACKED_SELECT
            // Only full rows of the existing stacked selector, never prefill.
            if (lane_step && M<=vm::kLaneMaxRows && index_mode==stacked && topk==2048u) {
                s.q.dispatch(s.k.stacked_select,arg,true,M,1,1,1024);
            } else
#endif
                s.q.dispatch(s.k.idx_select,arg,true,M);
        }
        s.q.dispatch(s.k.block_remap,mk::IdxSelectArgs{reinterpret_cast<float*>(block_ids),s.sel,0,0,topk},true,M,8);
    }
#endif
    void set_lane(uint32_t to) {
        if (to >= lanes) die("lane out of range");
        if (to == lane) return;
        const int64_t d = int64_t(to) - int64_t(lane);
        for (auto& s : r) {
            if (s.mtp.kv) {  // also while no drafts are made: a later variant may use them
#ifdef M5N_PACKED
                s.mtp.kv += d * int64_t(size_t(pitch) * mk::kKvRow);
                s.mtp.ikey += d * int64_t(size_t(pitch) * mk::kIkeyRow);
#else
                s.mtp.kv += d * int64_t(size_t(ctx_rows) * mk::kKvRow);
                s.mtp.ikey += d * int64_t(size_t(ctx_rows) * mk::kIkeyRow);
#endif
            }
            for (Block& b : s.blocks) {
                if (b.mixer == 'G') {
                    b.gdp.conv_ring += uint64_t(d * int64_t(size_t(8) * b.gdp.nh * 704 * sizeof(float)));
                    b.gdp.s_ring += uint64_t(d * int64_t(size_t(8) * b.gdp.nh * 64 * 128 * sizeof(float)));
                } else {
                    b.kv += d * int64_t(size_t(ctx_rows) * mk::kKvRow);
                    b.ikey += d * int64_t(size_t(ctx_rows) * mk::kIkeyRow);
                }
            }
        }
        lane = to;
    }

    // ---- recording ----
    struct Seg {
        Mat w;
        float* y;
        uint32_t stride;
    };
    // y[t] = W x[t], t < M, for up to four matrices that share the contiguous input rows x[t]; Seg.stride is the
    // output row stride. The kernel reads the weights once per group of <= 4 rows.
    // Choose deterministic Split-K factor for 128T 4x2 32x32 Q8 GEMM so every projection fills 60 CUs
    // (~288..384 WGs = 2.4..3.2 waves/SIMD) while keeping L2 partial buffer <= C * 12288 floats (~1.5 MB).
    static uint32_t choose_sk(uint32_t N, uint32_t K, uint32_t M) {
        const uint32_t mt = (M + 31u) / 32u;
        const uint32_t nt = (N + 31u) / 32u;
        const uint32_t base_wgs = mt * nt;
        if (base_wgs >= 256u) return 1u;
        const uint32_t nt64 = ((K >> 5) + 1u) >> 1;
        static constexpr uint32_t kCands[] = {8u, 6u, 4u, 3u, 2u};
        for (uint32_t sk : kCands) {
            if (base_wgs * sk > 384u) continue;
            const uint32_t t_per = (nt64 + sk - 1u) / sk;
            if (sk * N <= 12288u && t_per >= 6u && t_per * (sk - 1u) < nt64) return sk;
        }
        return 1u;
    }
    // Dispatch 128T 4x2 VGPR-prefetched BK=64 32x32 Q8 GEMM (strictly <=32x32 tiles, NEVER 64x64) + Split-K.
    void gemm_q8(Rank& s, bool bar, const Mat& w, const int8_t* xq, const float* xs, void* out_q, float* out_s,
                 uint32_t x_ld, uint32_t y_ld, uint32_t epi = 0u, bool /*small_tile*/ = false) {
        const uint32_t mt = (M + 31u) / 32u;
        const uint32_t nt = (w.rows + 31u) / 32u;
        const bool l2w = mt > 1u;
        const uint32_t sk = choose_sk(w.rows, w.cols, M);
        const uint32_t layout = w.packed ? 0x80000000u : 0u;
        if (w.packed && mt > 1) die("strip GEMM requires at most 32 rows");
        if (sk > 1u) bar = true;  // all split products share sk_part: the previous reduction must be done reading it
        if (sk <= 1u) {
            const vm::GemmQ8KA a{w.q, w.d, xq, xs, out_q, out_s, w.rows, w.cols, M, x_ld, y_ld, layout | 1u};
            const vjhsa::Kernel& kn = l2w
                ? (epi == 1u ? s.k.gemm32_crelu2_q8_l2 : (epi == 2u ? s.k.gemm32_splitq8_l2 : s.k.gemm32_l2))
                : (epi == 1u ? s.k.gemm32_crelu2_q8 : (epi == 2u ? s.k.gemm32_splitq8 : opt.pre_gemm ? s.k.gemm32_wide : s.k.gemm32));
            s.q.dispatch(w.packed ? (opt.pre_gemm && epi == 0 ? s.packedwide[0] : s.packed32[epi]) : kn, a, bar, mt, nt,
                         1u, 128u);
            return;
        }
        const vm::GemmQ8KA a{w.q, w.d, xq, xs, s.sk_part, nullptr, w.rows, w.cols, M, x_ld, w.rows, layout | sk};
        // Always barrier when sk > 1 so back-to-back Split-K GEMMs never race on shared s.sk_part.
        s.q.dispatch(w.packed       ? (opt.pre_gemm ? s.packedwide[1] : s.packed32[3])
                     : l2w          ? s.k.gemm32_sk_l2
                     : opt.pre_gemm ? s.k.gemm32_wide_sk
                                    : s.k.gemm32_sk,
                     a, true, mt, nt, sk, 128u);
        const vm::SkReduceKA ra{s.sk_part, out_q, out_s, w.rows, M, y_ld, sk};
        const vjhsa::Kernel& rkn = (epi == 1u) ? s.k.sk_reduce_crelu2_q8
                                 : (epi == 2u ? s.k.sk_reduce_splitq8 : s.k.sk_reduce_fp32);
        s.q.dispatch(rkn, ra, true, (w.rows + 127u) / 128u, M, 1u, 128u);
    }
    // Same product for many rows (fallback / MTP / legacy): quantize x once into scratch, then coalesced 32x32/16x32 GEMM.
    void gemm(Rank& s, bool bar, const float* x, const std::vector<Seg>& segs) {
        const uint32_t cols = segs[0].w.cols, slot = s.xslot++ % Rank::kXSlots;
        if (cols > vm::kDenseHidden || cols % 32) die("gemm: unsupported input width " + std::to_string(cols));
        int8_t* q = s.xq + size_t(slot) * cap * vm::kDenseHidden;
        float* d = s.xs + size_t(slot) * cap * (vm::kDenseHidden / 32);
        s.q.dispatch(s.k.quant, mk::QuantArgs{x, q, d, cols, 0, 0}, bar, (cols + 63) / 64, M, 1, 64);
        bool first = true;
        for (const Seg& g : segs) {
            gemm_q8(s, first, g.w, q, d, g.y, nullptr, cols, g.stride, 0u, false);
            first = false;
        }
    }
    // Rows [t, t + 4) of a multi-segment GEMV: arguments, workgroups and LDS bytes.
    // Launch shapes of the one-token path: row groups per workgroup of each product, column chunks of the experts' W2.
    struct Tune { uint32_t open = 7, lat = 4, out = 4, up = 4, ffn_down = 4, down = 1, down_m = 1; } tune;
    // Other launch shapes of multi-row steps, same results. load() needs every one that will be used; a change needs clear_cells(),
    // since a launch layout must always write the same exchange cells. up_wide: 1024-thread groups for the shared up product, all latents in one group (2..4 rows).
    // router_quick: the router's top 10 without lane shuffles, 2 and more rows. router_quick1, up_wide1: the same two for one row.
    // pre_gemm: the Q8 products of prompt chunks (fp32 and Split-K, up to 32 rows) with 16-byte LDS reads.
    // pre_router_gemm: the same for the bf16 router product.
    // up_wide8 (--lanes): up_wide for 5..8 rows, latents of four rows a group.
    // The three up_wide launches need tune.down (down_m) 1 or 2, otherwise the launch before them runs.
    // router_split (--lanes): 5..8 rows route in two groups of four rows, both the product and the top 10 (that one as router_quick).
    struct StepOpts { bool up_wide = false, router_quick = false, up_wide8 = false, router_split = false, router_quick1 = false, up_wide1 = false, pre_gemm = false, pre_router_gemm = false;
        StepOpts& operator|=(const StepOpts& o) {  // what load() has to prepare for both
            for (bool StepOpts::*b : {&StepOpts::up_wide, &StepOpts::router_quick, &StepOpts::up_wide8, &StepOpts::router_split, &StepOpts::router_quick1, &StepOpts::up_wide1, &StepOpts::pre_gemm, &StepOpts::pre_router_gemm}) this->*b |= o.*b;
            return *this;
        }
    } opt;
    // Pieces of one expert's down product: its loads depend on each other, so more pieces mean shorter chains.
    uint32_t down_chunks() const { return M > 1 ? tune.down_m : tune.down; }
    // A verify step (or prompt tail) of 2..4 rows on the kernels that overlap the exchanges and share Q8 inputs. They compute
    // what the one-token kernels compute, in the same order (tests/m5n_fast_emu).
    bool fast_ready() const { return merge && merge_m && cells && half && overlap && all_bf16; }
    bool fast_m() const { return (lane_step || (!kCompact && fast_opt && M <= vm::kFastMaxM)) && trunk && M >= 2 && merged() && fast_ready(); }
    uint64_t fast_steps = 0;  // forwards that really ran on the fast verify kernels
    // Q8 form of a normed read, written beside it on the one-token path and in a fast verify step; null for other vectors.
    uint8_t* q8_of(const float* x) const {
        const bool fast = fast_m();
        if (!fast && (!prequant || !merged() || M > 1)) return nullptr;
        for (const auto& s : r) {
            if (fast && use_mtp && x == s.hb[cur]) return s.headq;
            if (x == s.h) return s.hq;
            if (x == s.h2) return s.h2q;
            if (x == s.sc) return s.scq;
        }
        return nullptr;
    }
    // The compiled kernels hold accesses at fixed offsets up to 2052 bytes, used only for rows over 2048 wide. Never declare
    // less, so that every compiled access is inside the launch's LDS (it still fits all ten groups per CU).
    static constexpr uint32_t kGemvMinLds = 2304;
    struct GemvPart {
        GemvQ8FusedKA a;
        uint32_t wgs, lds;
        bool packed;
    };
    GemvPart gemv_part(uint32_t t, const float* x, const std::vector<Seg>& segs, uint32_t rg) {
        GemvPart p{};
        auto& a = p.a;
        a.m = std::min(M - t, ops::kGemvQ8FusedMaxM);
        a.rg = rg;
        p.packed = segs[0].w.packed;
        a.scale = 1.0f;
        for (const Seg& g : segs) {
            const uint32_t i = a.nseg++;
            a.cols = a.x_stride = g.w.cols;
            a.wq[i] = reinterpret_cast<uint64_t>(g.w.q);
            a.wd[i] = reinterpret_cast<uint64_t>(g.w.d);
            a.y[i] = reinterpret_cast<uint64_t>(g.y + size_t(t) * g.stride);
            a.y_stride[i] = g.stride;
            a.rows[i] = g.w.rows;
            if (p.packed != g.w.packed) die("mixed GEMV layouts");
            const uint32_t per = p.packed ? 16 : ops::gemv_q8_fused_rows_per_group(g.w.cols) * a.rg;
            p.wgs += (g.w.rows + per - 1) / per;
            a.wg_end[i] = p.wgs;
        }
        a.x = reinterpret_cast<uint64_t>(x + size_t(t) * a.cols);
        p.lds = std::max(ops::gemv_q8_fused_lds_bytes(a.m, a.cols), kGemvMinLds);
        return p;
    }
    void gemv(Rank& s, bool bar, const float* x, const std::vector<Seg>& segs, uint32_t rg = 4, uint64_t o_norm = 0, bool act = false) {
        if (M >= kGemmMinM && !lane_step) return gemm(s, bar, x, segs);
        for (uint32_t t = 0; t < M; t += ops::kGemvQ8FusedMaxM) {
            const GemvPart p = gemv_part(t, x, segs, rg);
            if (p.packed) {
                if (o_norm) {
                    if (t || segs.size() != 1) die("narrow output geometry");
                    FastSet o(M, 2);
                    o.add(segs[0].w, x, nullptr, segs[0].y, segs[0].stride, vm::kSegHNorm).o_norm =
                        reinterpret_cast<const float*>(o_norm);
                    return launch(s, o);
                }
                vm::GemvSetKA one{};
                one.g[0] = p.a;
                if (act) one.g[0].accumulate = ops::kGemvCrelu2;
                for (auto& end : one.end)
                    end = p.wgs;
                one.m = p.a.m;
                s.q.dispatch(s.short_set, one, bar && !t, p.wgs, 1, 1, 256, p.lds);
                continue;
            }
            if (!o_norm) {
                s.q.dispatch(act ? s.k.gemv_act : s.k.gemv, p.a, bar && !t, p.wgs, 1, 1, 256, p.lds);
                continue;
            }
            struct {  // second kernel argument: per-head RMSNorm weights applied to x (vj_m5n_gdp_step4 output)
                GemvQ8FusedKA a;
                uint64_t o_norm;
            } h{p.a, o_norm};
            s.q.dispatch(s.k.gemv_hnorm, h, bar && !t, p.wgs, 1, 1, 256, p.lds);
        }
    }
    // Independent products of one stage in one launch (one token).
    struct Set {
        vm::GemvSetKA a{};
        uint32_t ng = 0, nf = 0, gw = 0, fw = 0, lds = kGemvMinLds;
        bool f32 = false, packed = false;
        void add(GemvPart p, bool act) {
            if (ng == vm::kSetGemvs) die("set: too many products");
            if (act) p.a.accumulate = ops::kGemvCrelu2;
            if (ng && packed != p.packed) die("mixed GEMV set");
            packed = p.packed;
            a.g[ng++] = p.a;
            gw += p.wgs;
            lds = std::max(lds, p.lds);
            for (uint32_t i = ng - 1; i < vm::kSetGemvs; ++i) a.end[i] = gw;
        }
        void add(const vm::FmvKA& f, bool bf16) {
            if (nf == vm::kSetFmvs) die("set: too many products");
            a.f[nf] = f, a.bf16[nf] = bf16;
            f32 |= !bf16;
            fw += (f.rows + 3) / 4;
            if (!nf++) a.fend0 = fw;  // relative to the gemvs until launch
        }
        bool empty() const { return !ng && !nf; }
    };
    void launch(Rank& s, bool bar, Set t) {
        for (uint32_t i = 0; i < t.ng; ++i) t.a.g[i].ids = reinterpret_cast<uint64_t>(q8_of(reinterpret_cast<const float*>(t.a.g[i].x)));
        t.a.fend0 += t.gw;
        t.a.m = M;
        s.q.dispatch(t.packed ? s.short_set
                     : M > 1  ? (t.f32 ? s.k.gemv_set_m_f32 : s.k.gemv_set_m)
                     : t.f32  ? s.k.gemv_set_f32
                     : burst4 ? s.k.gemv_set4
                              : s.k.gemv_set,
                     t.a, bar, t.gw + t.fw, 1, 1, 256, t.lds);
    }
    // ---- fast verify step: products over all rows of the forward
    struct FastSet {
        vm::GemvSetFastKA a{};
        uint32_t wgs = 0;
        bool packed = false;
        FastSet(uint32_t m, uint32_t rg) { a.m = m, a.rg = rg; }
        // xd == null: each row of codes is followed by its scales.
        vm::FastSeg& add(const Mat& w, const void* xq, const float* xd, float* y, uint32_t stride, uint32_t flags = 0) {
            if (a.nseg == vm::kFastSetMaxSegs) die("fast set: too many products");
            if (a.nseg && packed != w.packed) die("mixed verify layouts");
            packed = w.packed;
            wgs += vm::fast_wgs(w.rows, w.cols, a.rg);
            return a.seg[a.nseg++] = vm::FastSeg{w.q, w.d, static_cast<const int8_t*>(xq), xd, y, nullptr, nullptr, nullptr, w.rows, w.cols, stride, 0, wgs, flags};
        }
    };
#ifdef M5N_TAGS
    vm::FastSeg snap{};
    uint8_t* saved=nullptr;
    unsigned cap_rows=0;
#endif
    void launch(Rank& s, const FastSet& t) {
#ifdef M5N_TAGS
        const auto label_set=[&](const char* kernel){
            if(!s.q.tag)return;
            std::string name=kernel;
            for(unsigned j=0;j<t.a.nseg;j++){
                const auto& g=t.a.seg[j];
                name+="_"+std::to_string(g.rows)+"x"+std::to_string(g.cols);
            }
            s.q.labels.back()=name;
        };
        if(s.q.tag)for(unsigned i=0;i<t.a.nseg;i++){
            const auto& g=t.a.seg[i];
            s.q.weights+=uint64_t(g.rows)*g.cols*34/32;
            if(&s==&r[0] && s.q.totals.empty())
                fprintf(stderr,"shape %u %u %u %u %u %u %u %u\n",t.a.m,t.a.rg,t.a.nseg,g.rows,g.cols,g.flags,t.a.router_wgs,t.a.gate_wgs);
        }
        if(abl==11 && !cap_rows && &s==&r[0] && t.a.nseg && t.a.seg[0].cols==3072){
            cap_rows=t.a.m;
            snap=t.a.seg[0];
            if(!saved)saved=(uint8_t*)s.q.alloc(131072);
            uint32_t n=cap_rows*3072;
            auto save=[&](uint8_t* dst,const void* src,uint32_t bytes){
                s.q.dispatch(s.k.state_copy,vm::StateCopyKA{uint64_t(dst),uint64_t(src),bytes,0},true,(bytes+4095)/4096);
            };
            save(saved,snap.xq,snap.xd?n:n+n/8);
            if(snap.xd)save(saved+n,snap.xd,n/8);
        }
#endif
#ifdef M5N_TEN
        if(lane_step && &s==&r[0]) for(uint32_t i=0;i<t.a.nseg;++i)
            dense_bytes+=uint64_t(t.a.seg[i].rows)*t.a.seg[i].cols*34/32;
#ifdef M5N_ONCE
        if(once && lane_step && t.a.m>=10 && t.a.m%10==0 && t.a.rg==2 && t.wgs>=30){
            bool ok=true;
            for(unsigned i=0;i<t.a.nseg;i++)ok&=t.a.seg[i].cols%1024==0 && !t.a.seg[i].flags;
            if(ok){
                bool first=true;
                if(t.a.gate_wgs || t.a.router_wgs)for(unsigned j=0;j<t.a.m;){
                    auto a=vm::lane_tile(t.a,j);
                    s.q.dispatch(s.k.gemv_fast[a.m],a,first,a.gate_wgs+a.router_wgs);
                    first=false;j+=a.m;
                }
                for(unsigned j=0;j<t.a.m;j+=10){
                    auto a=vm::lane_tile(t.a,j);
                    a.m=10;a.router_wgs=a.gate_wgs=0;
                    s.q.dispatch(s.k.gemv_fast[10],a,first,t.wgs,1,1,512);
                    first=false;
                }
#ifdef M5N_TAGS
                label_set("once10");
#endif
                return;
            }
        }
#endif
#ifdef M5N_WAVE_SPLIT
#ifdef M5N_PACKED
        if (t.packed) {
            auto a = t.a;
            const auto& g = a.seg[0];
            const bool up = g.flags == (vm::kSegCrelu2 | vm::kSegQ8Out);
            if (g.flags == vm::kSegHNorm) {
                if (a.m > 30 || a.nseg != 1 || g.rows != 3072 || g.cols != 512 || !g.o_norm) die("GDP output geometry");
                a.gdp.proj = reinterpret_cast<uint64_t>(s.norm_q);
                a.gdp.rec = reinterpret_cast<uint64_t>(s.norm_d);
                s.q.dispatch(s.split[2][2], a, true, a.m, 1, 1, 128);
                a.seg[0].xq = s.norm_q;
                a.seg[0].xd = s.norm_d;
            }
            const unsigned m = a.m;
            // Keep each projection's partition count fixed across verify widths.
            // A change in the K reduction changes rounding after a rejected draft.
            unsigned v, h, splits;
            bool fixed = m >= 8;
            for (unsigned j = 0; j < a.nseg; ++j)
                fixed &= a.seg[j].cols == 3072 && !a.seg[j].xd;
            if (fixed) {
                // K=3072, inline activation scales. Shape-specific register tiles.
                unsigned code;
                if (a.gate_wgs && a.router_wgs)
                    code = m == 10 || m == 18 || m == 20 ? 17 : m == 12 || m == 24 ? 29 : 5;
                else if (a.router_wgs)
                    code = m == 17 || m == 19 || m == 20 ? 21 : m % 4 == 0 || m == 30 ? 11 : 34;
                else if (a.gate_wgs)
                    code = m <= 16 ? 11 : m <= 21 ? 23 : m <= 24 ? 34 : m <= 27 ? 21 : 11;
                else if (g.rows == 4096)
                    code = m <= 10 || m == 20 ? 23 : m <= 14 || m >= 28 ? 11 : m <= 16 ? 23 : 34;
                else
                    code = m == 16 ? 11 : m <= 21 || m >= 27 ? 23 : 34;
                v = 44 + code;
                h = 4 + code / 12;
                splits = code % 12 >= 6 ? 8 : 4;
            } else {
                // Dynamic K or separate row scales. b0..23 specialize K=3072.
                if (g.cols == 3072) {
                    if (a.gate_wgs)
                        v = !a.router_wgs ? 11 : m <= 8 ? 3 : m <= 10 ? 7 : 10;
                    else if (a.router_wgs)
                        v = m <= 8 ? 2 : m <= 10 ? 7 : m <= 16 ? 10 : 11;
                    else if (g.rows == 4096)
                        v = m >= 25 ? 9 : 11;
                    else
                        v = m <= 10 ? 7 : 11;
                    if (m < 8) v = (v & ~3u) | (a.gate_wgs && a.router_wgs ? 2 : 3);
                } else if (g.cols == 1536)
                    v = m <= 16 ? 34 : 38;
                else if (g.cols == 4096)
                    v = m >= 12 && m <= 16 ? 42 : 34;
                else if (g.cols == 512)
                    v = m <= 8 ? 30 : m <= 13 ? 42 : m <= 16 ? 34 : m <= 20 ? 38 : 42;
                else
                    v = m <= 4 ? 30 : m <= 10 ? 34 : m <= 23 ? 38 : 42;
                h = 2 + v % 24 / 4;
                splits = 1u << (v & 3);
            }
            if (a.gate_wgs) a.gate_wgs = a.gdp.nh * ((m + 3) / 4);
            a.router_wgs *= (m + 7) / 8;
            unsigned end = a.gate_wgs + a.router_wgs, endr = 0, space = 0;
            for (unsigned j = 0; j < a.nseg; j++) {
                auto& seg = a.seg[j];
                seg.y_xd = s.tmp + space;
                space += seg.rows * m * splits;
                seg.y_q_cols = (endr += (seg.rows + 255) / 256);
                seg.wg_end = (end += ((seg.rows + 63) / 64 * ((m + h - 1) / h) * splits + 3) / 4);
            }
            if (space > 30 * 4 * 87392) die("partial buffer");
            s.q.dispatch(s.sp[v], a, !(up && g.rows != 4096), end);
            if (splits > 1) s.q.dispatch(s.red[v], a, true, endr, m);
            if (up) s.q.dispatch(s.ep, t.a, true, (g.rows + 255) / 256, m);
            return;
        }
        // Pair adjacent M tiles for each block of eight outputs. Each tile uses the original Q8 reduction.
        if (lane_step && t.a.rg == 2 && t.a.m >= 9 && t.a.m <= 30) {
            const unsigned m = t.a.m;
            const auto& g = t.a.seg[0];
            const bool open = t.a.gate_wgs || t.a.router_wgs;
            const bool down = g.xd && g.rows == 3072 && !g.flags && t.a.nseg == 1 &&
                              (g.cols == 1536 || g.cols == 1600 || g.cols == 1632 || g.cols == 4096) &&
                              (m >= 18 || (m >= 14 && m <= 16 && g.cols != 4096));
            const bool vocab = !open && t.a.nseg == 1 && g.cols == 3072 && g.rows >= 87000 && m >= 18;
            if (open || down || vocab) {
                auto a = t.a;
                const bool six = m <= 12 || m == 17 || (m == 18 && !down);
                const unsigned h = six ? 6 : 8;
                if (a.gate_wgs) a.gate_wgs = a.gdp.nh * ((m + 3) / 4);
                a.router_wgs *= (m + 7) / 8;
                unsigned end = a.gate_wgs + a.router_wgs;
                for (unsigned j = 0; j < a.nseg; ++j) {
                    auto& b = a.seg[j];
                    if (b.rows % 8 || b.flags || (!down && (b.cols != 3072 || b.xd))) die("Q8 tile layout");
                    b.wg_end = (end += b.rows / 8 * ((m + h - 1) / h));
                }
                s.q.dispatch(s.grid[2 * down + six], a, true, end);
                return;
            }
        }
#endif
        // Direct Q8 reads one weight block per wave across the active batch.
        // Narrower down and vocabulary projections benefit through 17 rows.
        if (lane_step && t.a.nseg == 1 && !t.a.gate_wgs && !t.a.router_wgs && t.a.m >= 8 && t.a.m <= vm::kLaneMaxRows) {
            auto a = t.a;
            auto& g = a.seg[0];
            const unsigned m = a.m;
            const bool up = g.cols == 3072 && (g.rows == 1376 || g.rows == 1344 || g.rows == 4096) &&
                            g.flags == (vm::kSegCrelu2 | vm::kSegQ8Out);
            // Both down callers use fxq/fxd, allocated for fast_rows() * kDenseHidden
            // bytes and 1/8 that many scale bytes. LDS fills the last 1024-column tile
            // before masking its inactive lanes, so the final row needs that padding.
            static_assert(vm::kDenseHidden >= 4096);
            const bool down = !g.flags && g.rows == 3072 &&
                              (g.cols == 1536 || g.cols == 1600 || g.cols == 1632 || g.cols == 4096);
            const bool vocab = !g.flags && g.cols == 3072 && g.rows >= 87000;
            if ((up || ((down || vocab) && m <= 17)) && !(g.rows % 8)) {
                g.wg_end = g.rows / 8;
                s.q.dispatch(s.direct[m], a, !(kCompact && up && g.rows != 4096), g.wg_end, 1, 1, 512);
                if (up) s.q.dispatch(s.ep, a, true, (g.rows + 255) / 256, m);
                return;
            }
        }
        // Keep the existing paths for other shapes and grouped router work.
        if (lane_step && t.a.nseg == 1 && !t.a.gate_wgs && !t.a.router_wgs &&
            (t.a.m == 10 || t.a.m == 20 || t.a.m == 30)) {
            auto a = t.a;
            auto& g = a.seg[0];
            const unsigned m = a.m;
            const bool up = g.cols == 3072 && (g.rows == 1376 || g.rows == 1344) && g.flags == (vm::kSegCrelu2 | vm::kSegQ8Out);
            const bool out = g.cols == 512 && g.rows == 3072 && g.flags == vm::kSegHNorm && m >= 20;
            if (up || out) {
                const unsigned idx = up ? (m == 10 ? 0 : 1) : (m == 20 ? 2 : 3);
                const auto& z = s.split[idx];
                if (out) {
                    a.gdp.proj = uint64_t(s.norm_q);
                    a.gdp.rec = uint64_t(s.norm_d);
                    s.q.dispatch(z[2], a, true, m, 1, 1, 128);
                    g.xq = s.norm_q;
                    g.xd = s.norm_d;
                }
                const unsigned tiles = (g.rows + 63) / 64, split = idx == 0 ? 4 : 2;
                const unsigned waves = std::max((m + 3) / 4, (239 + tiles * split) / (tiles * split));
                g.wg_end = tiles;
                a.gdp.proj = uint64_t(s.partial);
                // One float per lane, row and level of the binary reduction stack.
                const unsigned bytes = waves * 64 * 4 * sizeof(float) * (split == 4 ? 4 : 5);
                s.q.dispatch(z[0], a, true, tiles, split, 1, waves * 64, bytes);
                s.q.dispatch(z[1], a, true, tiles, m, 1, 64);
                return;
            }
            if (m == 10 && !g.flags && g.rows == 3072 &&
                (g.cols == 1536 || g.cols == 1600 || g.cols == 1632 || g.cols == 4096)) {
                g.wg_end = g.rows;
                s.q.dispatch(s.pure5, a, true, g.rows, 1, 1, 128);
                return;
            }
        }
#endif
        if (t.a.m > 8) {
            for (uint32_t first = 0; first < t.a.m;) {
                const auto a = vm::lane_tile(t.a, first);
                s.q.dispatch(s.k.gemv_fast[a.m], a, first == 0, a.gate_wgs + a.router_wgs + t.wgs);
                if(first && abl==3) s.q.dispatch(s.k.gemv_fast[a.m],a,true,a.gate_wgs+a.router_wgs+t.wgs);
                first += a.m;
            }
#ifdef M5N_TAGS
            label_set("gemv_set_fast");
#endif
            return;
        }
#endif
        if (vm::kLaneMaxRows <= 8 && opt.router_split && t.a.m > vm::kFastMaxM && t.a.router_wgs) {
            vm::GemvSetFastKA a = t.a;
            a.router_wgs *= 2;
            s.q.dispatch(s.k.gemv_split[a.m - 5], a, true, a.gate_wgs + a.router_wgs + t.wgs);
            return;
        }
        s.q.dispatch(s.k.gemv_fast[t.a.m], t.a, true, t.a.gate_wgs + t.a.router_wgs + t.wgs);
#ifdef M5N_TAGS
        label_set("gemv_set_fast");
#endif
    }
    static vm::Read read_of(const Gates& g, const float* gamma, float* out) {
        return {gamma, out, {g.g[0], g.g[1], g.g[2]}, nullptr};
    }
    vm::WriteMixKA mix_args(Rank& s, const Write* w, const float* u, const float* u2, std::initializer_list<vm::Read> reads) {
        vm::WriteMixKA a{};
        a.s = s.S;
        a.u = u;
        a.u2 = u2;
        if (w)
            for (int i = 0; i < 3; ++i) a.keep[i] = w->keep[i], a.write[i] = w->write[i];
        a.eps = 1e-5f;
        a.dim = D;
        for (const auto& rd : reads) {
            a.read[a.nreads] = rd;
            a.read[a.nreads++].q = q8_of(rd.out);
        }
        return a;
    }
    void write_mix(Rank& s, bool bar, const Write* w, const float* u, const float* u2, std::initializer_list<vm::Read> reads) {
        s.q.dispatch(s.k.mix, mix_args(s, w, u, u2, reads), bar, M, 1, 1, 1024);
    }
    float* head_in(Rank& s) const { return use_mtp ? s.hb[cur] : s.h; }
    // Reads that open block i (or the head read after the last block).
    vm::WriteMixKA open_args(Rank& s, const Write* w, const float* u, const float* u2, uint32_t i) {
        if (i == nblocks) return mix_args(s, w, u, u2, {read_of(head, s.head_norm, head_in(s))});
        Block& n = s.blocks[i];
        if (n.ffn == 'E')  // the routed path reads the state before the mixer writes it
            return mix_args(s, w, u, u2, {read_of(n.attn_read, n.attn_norm, s.h), read_of(n.moe_read, n.pre_exp_norm, s.sc)});
        return mix_args(s, w, u, u2, {read_of(n.attn_read, n.attn_norm, s.h)});
    }
    void open_reads(Rank& s, bool bar, const Write* w, const float* u, const float* u2, uint32_t i) {
        s.q.dispatch(fast_m() ? s.k.write_mix_fast : s.k.mix, open_args(s, w, u, u2, i), bar, M, 1, 1, 1024);
    }
    vm::AllreduceKA ar_args(uint32_t k, float* x, uint32_t count) {
        vm::AllreduceKA a{};
        a.x = x;
        for (uint32_t p = 0; p < R; ++p) a.inbox[p] = r[p].inbox, a.flags[p] = r[p].flags;
        a.status = r[k].status;
        a.me = k;
        a.count = count;
        a.seq = seq;
        a.half = half && merged();
        return a;
    }
    // Launch layouts of the merged exchanges; each owns its cells (AllreduceKA::tag).
    enum Layout : uint32_t { kMix1 = 0, kMixLat1 = 1, kDownMix = 2, kUpLat = 3, kMulti = 4, kUpLatM = 10 };  // kMulti + 2 (M - 2) + with latents; kUpLatM + M - 2
    // The multi-row layouts of 5 rows and more (steps over several chats) follow behind the others.
    static uint32_t mix_layout(uint32_t m) { return m <= vm::kFastMaxM ? kMulti + 2 * (m - 2) : vm::kCellClasses + 2 * (m - vm::kFastMaxM - 1); }
    static uint32_t lat_layout(uint32_t m) { return m <= vm::kFastMaxM ? kUpLatM + m - 2 : mix_layout(m) + 1; }
    size_t cell_bytes = 0;
    // The cells and their counters as after load(). Nothing may be running.
    void clear_cells() {
        drop_recorded();
        flush();
        for (auto& s : r) vjhsa::check(hsa_amd_memory_fill(s.cells, 0, cell_bytes / 4), "fill cells");
        used = used_done = {};
    }
    // A layout's counter moves only when its cells are written. Otherwise switching cells off and on again could make the
    // 16-bit tag wrap onto cells that were never rewritten, and a reader would accept stale values.
    void count_cells(uint32_t layout) { if (cells && half && merged()) ++used[layout]; }
    vm::AllreduceKA cell_args(vm::AllreduceKA a, uint32_t layout) const {
        if (!cells || !a.half) return a;
        const size_t per = size_t(kExchangeTiles) * 1024, bank = (size_t(layout) * 2 + (used[layout] & 1)) * R;
        for (uint32_t p = 0; p < R; ++p) {
            a.tx[p] = r[p].cells + (bank + a.me) * per;
            a.rx[p] = r[a.me].cells + (bank + p) * per;
        }
        if (layout >= kLaneCellClasses) a.seq = used[layout];  // 32-bit epoch for this width, including after a recorded-step discard
        a.tag = used[layout] & 0xFFFFu;
        return a;
    }
    // One token: exchange buf (with the experts' latent sum behind it) and apply the state update in the same launch.
    // Row stride of hid2 in a MoE block: the shared hidden values of this rank, then its 256 columns of the latent.
    static uint32_t lat_stride(uint32_t rank) { return vm::kExpertHiddenSplit[rank] + kLatShare; }
    void exchange_mix(float* Rank::* buf, const std::function<vm::WriteMixKA(Rank&)>& mix, const std::function<mk::NormArgs(Rank&)>& norm = {}) {
        ++seq;
        if (fast_m() && norm) die("fast verify: the latent has its own exchange");
        const bool row_mix = kCompact && lanes>1 && M>=9 && M<=vm::kLaneMaxRows && fast_m() && cells && half && merged();
        const uint32_t layout = row_mix ? kLaneCellClasses + M - 9 : M == 1 ? (norm ? kMixLat1 : kMix1) : mix_layout(M) + (norm ? 1 : 0);
        count_cells(layout);
        for (uint32_t k = 0; k < R; ++k) {
            Rank& s = r[k];
            if (fast_m()) {
                s.q.dispatch(row_mix ? s.row_mix : s.k.ar_mix_fast, vm::MixFastKA{cell_args(ar_args(k, s.*buf, M * D), layout), mix(s)}, true, M, 1, 1, 1024, 0, ar_system);
                continue;
            }
            vm::ArMixKA a{cell_args(ar_args(k, s.*buf, M * (norm ? D + vm::kLatentDim : D)), layout), mix(s), {}, {}, k * kLatShare, M, lat_stride(k)};
            if (norm) {
                a.red = mk::ReduceArgs{s.mpart, s.tokref, s.rw, nullptr, down_chunks()};
                a.norm = norm(s);
            }
            s.q.dispatch(M > 1 ? s.k.ar_mix_m : s.k.ar_mix, a, true, norm ? 2 * M : M, 1, 1, 1024, 0, ar_system);
        }
    }
    void allreduce(float* Rank::* buf, uint32_t total, bool latent = false) {
      for (uint32_t off = 0; off < total; off += vm::kArCap) {
        const uint32_t count = std::min(total - off, vm::kArCap);
        ++seq;
        for (uint32_t k = 0; k < R; ++k) {
            const vm::AllreduceKA a = ar_args(k, r[k].*buf + off, count);
            if (latent) {
                Rank& s = r[k];
                static_assert(kChunk == 4);
                const struct { vm::AllreduceKA ar; mk::ReduceArgs red; uint32_t split; } f{
                    a, mk::ReduceArgs{s.mpart, s.tokref, s.rw, nullptr, kChunk}, D};
                s.q.dispatch(s.k.reduce_allreduce, f, true, (count + 255) / 256, 1, 1, 256, 0, ar_system);
                continue;
            }
            r[k].q.dispatch(r[k].k.allreduce, a, true, (count + 255) / 256, 1, 1, 256, 0, ar_system);
        }
      }
    }

    // The mixer and the routed path are independent chains. Kernels of one level run side by side: only the first
    // packet of a level carries the barrier bit.
    using Op = std::function<void(bool)>;
    struct Levels {
        std::vector<std::vector<Op>> v;
        std::vector<Set> sets;  // one token: the stage's matrix products, launched together
        Set& set(size_t i) {
            if (v.size() <= i) v.resize(i + 1);
            if (sets.size() <= i) sets.resize(i + 1);
            return sets[i];
        }
        void at(size_t i, Op op) {
            if (v.size() <= i) v.resize(i + 1);
            v[i].push_back(std::move(op));
        }
    };
    void emit(Rank& s, Levels& lv) {
        for (size_t i = 0; i < lv.v.size(); ++i) {
            bool bar = true;
            if (i < lv.sets.size() && !lv.sets[i].empty()) launch(s, bar, lv.sets[i]), bar = false;
            for (auto& op : lv.v[i]) op(bar), bar = false;
        }
    }
    template <class A>
    Op kernel(Rank& s, const vjhsa::Kernel& k, const A& args, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
              uint32_t block = 256) {
        return [this, &s, &k, args, gx, gy, gz, block](bool bar) { s.q.dispatch(k, args, bar, gx, gy, gz, block); };
    }
    bool merged() const { return merge && (M == 1 || (merge_m && (lane_step || M <= ops::kGemvQ8FusedMaxM))); }
    void mv(Levels& lv, size_t i, Rank& s, const float* x, std::vector<Seg> segs, uint32_t rg = 4) {
        if (merged()) return lv.set(i).add(gemv_part(0, x, segs, rg), false);
        lv.at(i, [this, &s, x, segs, rg](bool bar) { gemv(s, bar, x, segs, rg); });
    }

    // y[t] = W x[t] (small fp32 W, `rows` outputs) for every row of the forward.
    void fmv(Rank& s, Levels& lv, const float* w, const float* x, float* y, uint32_t rows, bool bf16 = false) {
        if (merged()) return lv.set(0).add(vm::FmvKA{w, x, y, rows}, bf16);
        lv.at(0, kernel(s, bf16 ? s.k.fmv_bf16 : s.k.fmv, vm::FmvKA{w, x, y, rows}, (rows + 3) / 4, M));
    }
    // Key side of the attention state: KV and indexer-key caches, rows [pos, pos+M).
    void attention_state(Rank& s, Block& b, Levels& L_) {
        mv(L_, 0, s, s.h, {{b.k, s.kf, mk::kHeadDim}, {b.v, s.vf, mk::kHeadDim}, {b.idx_k, s.ikf, mk::kIdxDim}});
        L_.at(1, kernel(s, s.k.layernorm, mk::LayerNormArgs{s.ikf, b.kn_w, b.kn_b, s.ikn, mk::kIdxDim, 1e-6f}, M));
        L_.at(1, kernel(s, s.k.kv_append, mk::KvAppendArgs{s.kf, s.vf, b.kv, pos}, 4, M, 1, 64));
        // idx_prep writes the key cache; its query outputs are unused here (iqf/wp of the last forward).
        L_.at(2, kernel(s, s.k.idx_prep, mk::IdxPrepArgs{s.ikn, s.iqf, s.wp, b.ikey, s.iqrow, s.iw, pos}, M));
    }

    void sparse_attention(Rank& s, Block& b, Levels& L_) {
        const uint32_t nh = b.q.rows / mk::kHeadDim, n = pos + M;
        const uint32_t nchunk = (std::min(n, topk) + mk::kChunk - 1) / mk::kChunk;
        mv(L_, 0, s, s.h, {{b.q, s.q_att, b.q.rows}});
        mv(L_, 0, s, s.h, {{b.k, s.kf, mk::kHeadDim}, {b.v, s.vf, mk::kHeadDim}, {b.idx_k, s.ikf, mk::kIdxDim}});
        L_.at(0, kernel(s, s.k.layernorm, mk::LayerNormArgs{s.h, b.qn_w, b.qn_b, s.xn, D, 1e-6f}, M));
        fmv(s, L_, b.idx_proj, s.h, s.wp, mk::kIdxHeads);
        L_.at(1, kernel(s, s.k.layernorm, mk::LayerNormArgs{s.ikf, b.kn_w, b.kn_b, s.ikn, mk::kIdxDim, 1e-6f}, M));
        mv(L_, 1, s, s.xn, {{b.idx_q, s.iqf, mk::kIdxHeads * mk::kIdxDim}});
        L_.at(1, kernel(s, s.k.kv_append, mk::KvAppendArgs{s.kf, s.vf, b.kv, pos}, 4, M, 1, 64));
        L_.at(1, kernel(s, s.k.attn_q, mk::AttnQArgs{s.q_att, s.qrow}, 2, M * nh, 1, 64));
        L_.at(2, kernel(s, s.k.idx_prep, mk::IdxPrepArgs{s.ikn, s.iqf, s.wp, b.ikey, s.iqrow, s.iw, pos}, M));
        size_t lv = 3;
        if (n > topk) {  // below the top-k every causal position is attended
            L_.at(lv++, kernel(s, s.k.idx_score, mk::IdxScoreArgs{b.ikey, s.iqrow, s.iw, s.score, pos, ctx_rows}, M,
                               (n + 63) / 64, 1, 64));
            L_.at(lv++, kernel(s, s.k.idx_select, mk::IdxSelectArgs{s.score, s.sel, pos, ctx_rows, topk}, M));
        }
        L_.at(lv++, kernel(s, s.k.attn_chunk,
                           mk::AttnChunkArgs{s.qrow, b.kv, s.sel, s.apart, s.astat, pos, nh, nchunk, topk}, M, nchunk));
        L_.at(lv++, kernel(s, s.k.attn_merge, mk::AttnMergeArgs{s.apart, s.astat, s.o_att, pos, nh, nchunk, topk}, nh, M));
        mv(L_, lv, s, s.o_att, {{b.o, s.u, D}});
    }

    // One token: the same block with one launch per stage. Below the top-k every causal key is attended, so the index
    // queries are not needed; the index keys are still kept for later positions.
    // The experts' second matrix does not need the mixer's exchange and the shared FFN does not need the experts, so
    // the two exchanges of such a block run beside them (exchange_overlapped).
    bool overlaps(const Block& b) const { return !kCompact && overlap && M == 1 && merged() && b.ffn == 'E' && b.mixer == 'G'; }
    void exchange_overlapped(const std::function<Block&(Rank&)>& blk) {
        ++seq;
        count_cells(kDownMix);
        count_cells(kUpLat);
        const uint32_t items = mk::item_capacity(1);
        const bool wide1 = opt.up_wide1 && cells && half && down_chunks() <= 2;  // the same cells as up_lat
        for (uint32_t k = 0; k < R; ++k) {
            Rank& s = r[k];
            Block& b = blk(s);
            vm::DownMixKA a{cell_args(ar_args(k, s.u, D), kDownMix), mix_args(s, &b.attn_write, s.u, nullptr, {read_of(b.ffn_read, b.ffn_norm, s.h2)}),
                                  mk::DownArgs{b.w2, b.stride, s.items, s.nitems, s.mh, s.hsc, s.mpart, b.hs, down_chunks()}, items};
            if (wide1) a.mix.read[0].q = s.h2q;  // with or without tune.prequant
            s.q.dispatch(s.k.down_mix, a, true, 1 + items * (vm::kLatentDim / 256) * tune.down, 1, 1, 1024, 0, ar_system);
            if (wide1) {
                const uint32_t w = lat_stride(k), wgs = vm::fast_wgs(b.up.rows, D, 8);  // 32 rows a group
                const vm::UpLatFastKA l{vm::FastSeg{b.up.q, b.up.d, reinterpret_cast<const int8_t*>(s.h2q), nullptr, s.hid2, s.fxq, s.fxd, nullptr, b.up.rows, D, w, w, wgs, vm::kSegCrelu2},
                                        cell_args(ar_args(k, s.u, D + vm::kLatentDim), kUpLat), mk::ReduceArgs{s.mpart, s.tokref, s.rw, nullptr, down_chunks()},
                                        mk::NormArgs{nullptr, b.routed_norm, s.hid2 + b.hs, 1, 1, 1e-5f}, k * kLatShare, 1, 2};
                s.q.dispatch(s.k.up_lat_wide1, l, true, 1 + wgs, 1, 1, 1024, 0, ar_system);
                continue;
            }
            GemvPart g = gemv_part(0, s.h2, {{b.up, s.hid2, b.up.rows}}, tune.up);
            g.a.ids = reinterpret_cast<uint64_t>(q8_of(s.h2));
            const vm::UpLatKA l{g.a, cell_args(ar_args(k, s.u, D + vm::kLatentDim), kUpLat), mk::ReduceArgs{s.mpart, s.tokref, s.rw, nullptr, down_chunks()},
                                mk::NormArgs{nullptr, b.routed_norm, s.hid2 + b.hs, 1, 1, 1e-5f}, k * kLatShare};
            s.q.dispatch(s.k.up_lat, l, true, 1 + g.wgs, 1, 1, 256, g.lds, ar_system);
        }
    }
    // The compact expert and update workgroups share one dispatch.
    void exchange_overlapped_fast(const std::function<Block&(Rank&)>& blk) {
        ++seq;
        // The row transfer uses the same pooled width, alternating banks and
        // full epoch as standalone row_mix. Keep the latent layout separate.
#ifdef M5N_FUSED_ROWS
        const bool rows_down = kCompact && lanes > 1 && M >= 9 && M <= vm::kLaneMaxRows && fast_m() && cells && half && merged();
#else
        constexpr bool rows_down = false;
#endif
        const uint32_t up_rg = 8, items = mk::item_capacity(M);
        const uint32_t l_mix = rows_down ? kLaneCellClasses + M - 9 : mix_layout(M);
        const uint32_t l_lat = rows_down && int8_rows ? l_mix + row_layouts : lat_layout(M);
        count_cells(l_mix);
        count_cells(l_lat);
        for (uint32_t k = 0; k < R; ++k) {
            Rank& s = r[k];
            Block& b = blk(s);
            const vm::DownMixFastKA a{cell_args(ar_args(k, s.u, M * D), l_mix), mix_args(s, &b.attn_write, s.u, nullptr, {read_of(b.ffn_read, b.ffn_norm, s.h2)}),
                                      mk::DownArgs{b.w2, b.stride, s.items, s.nitems, s.mh, s.hsc, s.mpart, b.hs, down_chunks()}, items, M};
#ifdef M5N_PACKED
            if (down_chunks() != 1) die("compact expert down requires one chunk");
            const auto& down = rows_down ? s.row_down[M > 17] : s.fuse8[M > 17];
            s.q.dispatch(down, a, true, M + items * (vm::kLatentDim / 256), 1, 1, 1024, 0, ar_system);
#else
            s.q.dispatch(s.k.down_mix_fast, a, true, M + items * (vm::kLatentDim / 256) * down_chunks(), 1, 1, 1024, 0, ar_system);
#endif
            const uint32_t w = lat_stride(k), wgs = vm::fast_wgs(b.up.rows, D, up_rg);
            if (b.up.rows + kLatShare != w || b.up.rows % 32) die("shared hidden rows");
            const bool wide = down_chunks() <= 2 && (M <= vm::kFastMaxM ? opt.up_wide : opt.up_wide8);
            const vm::UpLatFastKA l{vm::FastSeg{b.up.q, b.up.d, reinterpret_cast<const int8_t*>(q8_of(s.h2)), nullptr, s.hid2, s.fxq, s.fxd, nullptr,
                                                b.up.rows, D, w, w, wgs, vm::kSegCrelu2 | vm::kSegQ8Out},
                                    cell_args(ar_args(k, s.u, M * (D + vm::kLatentDim)), l_lat), mk::ReduceArgs{s.mpart, s.tokref, s.rw, nullptr, down_chunks()},
                                    mk::NormArgs{nullptr, b.routed_norm, s.hid2 + b.up.rows, 1, M, 1e-5f}, k * kLatShare, M, wide ? up_rg / 4 : up_rg};
#ifdef M5N_TEN
            if (M > 4 || b.up.packed) {
                // Only the m latent exchange groups use this kernel. All rows
                // still share the same allreduce layout and sequence tag.
#ifdef M5N_INT8_ROWS
                const auto& latent = rows_down ? s.latent_i8 : s.k.up_lat_fast[1];
#else
                const auto& latent = s.k.up_lat_fast[1];
#endif
                s.q.dispatch(latent, l, true, M, 1, 1, 256, 0, ar_system);
                FastSet t(M, up_rg);
                t.a.seg[0] = l.up;
                t.packed = b.up.packed;
                t.a.nseg = 1;
                t.wgs = wgs;
                launch(s,t);
                continue;
            }
#endif
            if (wide) {  // the same 32 rows a group, on 16 waves
                s.q.dispatch(M > vm::kFastMaxM ? s.k.up_lat_wide8[M > 6] : s.k.up_lat_wide, l, true, (M + 3) / 4 + wgs, 1, 1, 1024, 0, ar_system);
                continue;
            }
            s.q.dispatch(M > vm::kFastMaxM ? s.k.up_lat_lanes : s.k.up_lat_fast[M > 2], l, true, M + wgs, 1, 1, 256, 0, ar_system);
        }
    }
    // The launches of mixer_and_routed_merged for a fast verify step: the GDP gate logits and the bf16 router run beside the
    // opening products, the experts' down products wait for exchange_overlapped_fast.
    void mixer_and_routed_fast(Rank& s, Block& b) {
        const bool moe = b.ffn == 'E', gdp = b.mixer == 'G';
        uint32_t n = pos + M;  // keys the longest row sees
        const uint32_t nh = gdp ? b.gdp.nh : b.q.rows / mk::kHeadDim;
        if (lane_step) {
            n = 0;
            for (uint32_t t = 0; t < M; ++t) n = std::max(n, (lane_rows.row[t] & vm::kPositionMask) + 1);
        }
#ifdef M5N_PACKED
        const bool draft = lane_step && &b == &s.mtp;
        const unsigned topk = draft ? dwindow : this->topk;
        const bool select = !draft && !gdp && n > topk;
        auto physical = lane_rows;
        if (draft) {
            physical.lane_rows = pitch;
            for (unsigned t = 0; t < M; ++t)
                physical.row[t] &= ~(vm::kPositionMask ^ (ring - 1));
        }
#else
        const bool select = !gdp && n > topk;
#endif
        FastSet t0(M, 2);
        vm::Stage1KA s1{};
        const uint8_t* xq = q8_of(s.h);
        if (gdp) {
            t0.add(b.q, xq, nullptr, s.proj, nh * 768);
            t0.add(b.k, xq, nullptr, s.proj + nh * 128, nh * 768);
            t0.add(b.v, xq, nullptr, s.proj + nh * 512, nh * 768);
            t0.add(b.og, xq, nullptr, s.proj + nh * 704, nh * 768);
            vm::GdpKA a = b.gdp;
            a.proj = reinterpret_cast<uint64_t>(s.proj);
            a.x = reinterpret_cast<uint64_t>(s.h);
            a.out = reinterpret_cast<uint64_t>(s.mixv);
            a.rec = reinterpret_cast<uint64_t>(s.rec);
            a.pos = pos;
            a.m = M;
            t0.a.gdp = s1.gdp = a;
            t0.a.gate_wgs = nh * (M > vm::kFastMaxM ? 2 : 1);
            s1.gdp_wgs = nh * 4 * (lane_step ? lane_rows.runs : 1);
        } else {
            t0.add(b.q, xq, nullptr, s.q_att, b.q.rows);
            t0.add(b.k, xq, nullptr, s.kf, mk::kHeadDim);
            t0.add(b.v, xq, nullptr, s.vf, mk::kHeadDim);
            t0.add(b.idx_k, xq, nullptr, s.ikf, mk::kIdxDim);
            s1.ln = mk::LayerNormArgs{s.ikf, b.kn_w, b.kn_b, s.ikn, mk::kIdxDim, 1e-6f};
            s1.ln_wgs = M;
            s1.kv = mk::KvAppendArgs{s.kf, s.vf, b.kv, pos};
            s1.q = mk::AttnQArgs{s.q_att, s.qrow};
            s1.attn_waves = M * (4 + 2 * nh);
        }
        if (moe) {
            t0.add(b.lat_down, q8_of(s.sc), nullptr, s.z, vm::kLatentDim);
            t0.a.router = vm::FmvKA{b.gate, s.sc, s.lg, vm::kExpertCount};
            t0.a.router_wgs = (vm::kExpertCount + 3) / 4;
            s1.router = mk::RouterArgs{s.lg, b.bias, s.ids, s.rw, 3.16f, nullptr, nullptr, nullptr};
            s1.plan = mk::PlanArgs{s.ids, s.items, s.tokref, s.nitems, M};
            s1.quant = mk::QuantArgs{s.z, s.zq, s.zs, vm::kLatentDim, 0, 1};
            s1.moe_waves = M * (vm::kLatentDim / 64);
        }
        launch(s, t0);
        if (select) {
            s.q.dispatch(s.k.fmv, vm::FmvKA{b.idx_proj, s.h, s.wp, mk::kIdxHeads}, false, (mk::kIdxHeads + 3) / 4, M);
            s.q.dispatch(b.idx_q.packed ? s.norm3072 : s.k.layernorm,
                         mk::LayerNormArgs{s.h, b.qn_w, b.qn_b, s.xn, D, 1e-6f}, true, M);
        }
        const bool replay_gdp = replay && gdp && lane_step;
        if (replay_gdp) {
            vm::GdpReplayKA ka{};
            ka.g = s1.gdp;
            if (lane_rows.runs > std::size(ka.runs)) die("GDP replay run count");
            for (uint32_t j = 0; j < lane_rows.runs; ++j) {
                const uint32_t run = lane_rows.run[j], i = run & 255, packed = lane_rows.row[i];
                const uint32_t l = packed >> vm::kPositionBits, p = packed & vm::kPositionMask;
                const uint32_t start = replay_live[l] ? replay_origin[l] : p;
                if (p < start || !(run >> 8) || (run >> 8) > vm::kGdpStepMaxM) die("GDP replay history");
                ka.runs[j] = {i, l, p, run >> 8, start};
            }
            s.q.dispatch(s.k.gdp_replay, ka, true, nh, 4, lane_rows.runs);
            s1.gdp_wgs = 0;  // the existing stage still routes MoE alongside GDP
        }
        const uint32_t s1_wgs = s1.gdp_wgs + s1.ln_wgs + moe + (s1.moe_waves + s1.attn_waves + 3) / 4;
#ifdef M5N_TEN
        if (lane_step) {
            s1.gdp_wgs /= 4;  // convolution once per lane/head, recurrence in four groups
            const uint32_t total = s1.gdp_wgs + s1.ln_wgs + (s1.moe_waves + s1.attn_waves + 3) / 4;
            if(gdp && abl==2)s1.gdp.pos=~0u;
#ifdef M5N_PACKED
            const vm::Stage1LanesKA ka{s1, physical};
#else
            const vm::Stage1LanesKA ka{s1, lane_rows};
#endif
            if(total) s.q.dispatch(s.k.stage1_lanes, ka, !select && !replay_gdp, total);
#ifdef M5N_PACKED
            if (moe) s.q.dispatch(s.pick, s1.router, false, M, 1, 1, 64);
#else
            if (moe) s.q.dispatch(s.k.router, s1.router, false, M, 1, 1, 64);
#endif
            if (gdp && !replay_gdp) s.q.dispatch(s.k.recur_lanes, ka, true, 4 * s1.gdp_wgs);
#ifdef M5N_PACKED
            // The recurrence barrier already waits for pick. Grouping and recurrence write disjoint buffers.
            if (moe) s.q.dispatch(s.group[M > 17], s1.plan, !(gdp && !replay_gdp), 1);
#else
            if (moe) s.q.dispatch(s.k.plan, s1.plan, true, 1);
#endif
        } else
#endif
        if (!s1_wgs) { /* replay is the entire stage of a dense GDP layer */ }
        else if (lane_step && moe && opt.router_split && M > vm::kFastMaxM) s.q.dispatch(s.k.stage1_split, vm::Stage1SplitKA{{s1, lane_rows}, s.routed}, !select && !replay_gdp, s1_wgs + 1);
        else if (lane_step) s.q.dispatch(opt.router_quick ? s.k.stage1_lanes_quick : s.k.stage1_lanes, vm::Stage1LanesKA{s1, lane_rows}, !select && !replay_gdp, s1_wgs);
        else if (vm::kLaneMaxRows <= 8 && opt.router_quick) {  // the rows are one chat
            vm::LaneRows one{};
            one.m = M, one.runs = 1, one.lane_rows = ctx_rows;
            for (uint32_t t = 0; t < M; ++t) one.row[t] = pos + t;
            one.run[0] = M << 8;
            s.q.dispatch(s.k.stage1_lanes_quick, vm::Stage1LanesKA{s1, one}, !select, s1_wgs);
        } else s.q.dispatch(s.k.stage1_fast, s1, !select, s1_wgs);
        if (select && b.idx_q.packed) {
            FastSet ix(M, 2);
            ix.add(b.idx_q, s.xn, nullptr, s.iqf, mk::kIdxHeads * mk::kIdxDim);
            launch(s, ix);
        } else if (select)
            gemv(s, true, s.xn, {{b.idx_q, s.iqf, mk::kIdxHeads * mk::kIdxDim}});
        vm::Stage2FastKA s2{};
        s2.m = M;
        s2.rg = 2;
        if (moe) {
            s2.items = mk::item_capacity(M);
            s2.up = mk::UpArgs{b.w1, b.stride, s.items, s.nitems, s.zq, s.zs, s.mh, s.hsc, b.hs};
        }
        const uint32_t up_wgs = s2.items * ((b.hs + 63) / 64);
        const auto stage2 = [&](uint32_t wgs, bool barrier = true) {
#ifdef M5N_PACKED
            if (lane_step) {
#ifdef M5N_PACKED
                if (s2.prep_wgs)
                    s.q.dispatch(s.k.stage2_lanes[0], vm::Stage2LanesKA{s2, physical}, barrier, s2.prep_wgs);
#else
                if (s2.prep_wgs) s.q.dispatch(s.k.stage2_lanes[0], vm::Stage2LanesKA{s2, lane_rows}, barrier, s2.prep_wgs);
#endif
                if (moe) s.q.dispatch(s.xup[M > 17], s2.up, barrier && !s2.prep_wgs, up_wgs);
            }
#else
            if (lane_step) s.q.dispatch(s.k.stage2_lanes[vm::kLaneMaxRows <= 8 && M > vm::kFastMaxM], vm::Stage2LanesKA{s2, lane_rows}, barrier, wgs);
#endif
            else s.q.dispatch(s.k.stage2_fast[M > 2], s2, true, wgs);
        };
        if (gdp) {
            FastSet o(M, s2.rg);
            o.add(b.o, s.mixv, nullptr, s.u, D, vm::kSegHNorm).o_norm = reinterpret_cast<const float*>(b.gdp.o_norm);
            if (!moe) return launch(s, o);
#ifdef M5N_TEN
            if (lane_step) {
                launch(s, o);
                return stage2(up_wgs, !kCompact);
            }
#endif
            s2.o = o.a.seg[0];
            s2.o_wgs = o.wgs;
            return stage2(s2.o_wgs + up_wgs);
        }
        s2.prep = mk::IdxPrepArgs{s.ikn, s.iqf, s.wp, b.ikey, s.iqrow, s.iw, pos};
        s2.prep_wgs = M;
        const uint32_t nchunk = (std::min(n, topk) + mk::kChunk - 1) / mk::kChunk;
        FastSet o(M, s2.rg);
        o.add(b.o, s.fxq, s.fxd, s.u, D);
        if (lane_step) {
            if (!moe) die("lanes: an attention block without experts");
            stage2(M + up_wgs);
            auto* chosen=s.sel;
            bool reuse=false;
#ifdef M5N_RADIX
            if (select && (index_mode==cross || index_mode==stacked) && b.reuse_previous) reuse=true;
            if (select && index_mode==stride2 && b.prior_indices) {
                chosen=b.prior_indices;
                reuse=b.prior_rows.m==M;
                for(uint32_t t=0;t<M && reuse;++t)
                    reuse=lane_rows.row[t]==b.prior_rows.row[t]+1;
                if(!reuse) b.prior_rows=lane_rows;
            }
#endif
#ifdef M5N_RADIX
            if (select && (index_mode==coarse || index_mode==stacked) && topk==2048 && n>=65536 && !reuse) {
                bool full=true;
                for(uint32_t t=0;t<M;++t)full&=(lane_rows.row[t]&vm::kPositionMask)>=65536;
                if(full) {
                    coarse_scan(s,b,lane_rows);
                    reuse=true;
                }
            }
#endif
            const bool paired=abl==1 && M==20 && lane_rows.runs==10;
            auto scan=lane_rows;
            if(paired){
                scan.m=M/2;
                for(unsigned t=0;t<scan.m;++t)scan.row[t]=lane_rows.row[t*2];
            }
            if (select && !reuse) {
                s.q.dispatch(s.k.idx_score_lanes, vm::IdxScoreLanesKA{{b.ikey, s.iqrow, s.iw, s.score, uint32_t(paired), ctx_rows}, scan}, true, scan.m, (n + 63) / 64, 1, 64);
#ifdef M5N_RADIX
                if(index_mode!=original && n>=32768 && ctx_rows<=262144) {
                    for(uint32_t pass=0;pass<=5;++pass) {
                        const vm::IdxSelectLanesKA arg{{s.score,chosen,pass,ctx_rows,topk},scan};
                        s.q.dispatch(s.k.radix_slab,arg,true,scan.m,64);
                        if(pass<5) s.q.dispatch(s.k.radix_merge,arg,true,scan.m);
                    }
                } else
#endif
                s.q.dispatch(s.k.idx_select_lanes, vm::IdxSelectLanesKA{{s.score, chosen, 0, ctx_rows, topk}, lane_rows}, true, M);
            }
#ifdef M5N_PACKED
            auto hist = lane_rows;
            if (draft) {
                hist.lane_rows = pitch;
                if (n > topk) s.q.dispatch(s.recent, DraftRows{lane_rows, topk, s.sel}, false, M);
            }
#ifdef M5N_FULL_CHUNK
            // All rows need a complete, unpaired selection. Keep the general
            // launch for dense prefixes, partial chunks, MTP and short tails.
            bool full_chunk = !draft && !paired && topk == 2048 && nchunk == 16 &&
                              (nh == 5 || nh == 6) && M >= 9 && M <= vm::kLaneMaxRows;
            for (unsigned t = 0; full_chunk && t < M; ++t)
                full_chunk = (hist.row[t] & vm::kPositionMask) >= topk;
            if (full_chunk) {
                const vm::AttnChunkLanesKA arg{{s.qrow, b.kv, chosen, s.apart, s.astat, 0, nh, nchunk, topk}, hist};
                s.q.dispatch(s.k.full_chunk, arg, true, M, 16, 1, 256);
            } else
#endif
            s.q.dispatch(
                s.k.attn_chunk_lanes,
                vm::AttnChunkLanesKA {
                    {s.qrow, b.kv, chosen, s.apart, s.astat, uint32_t(paired), nh, nchunk, topk}, hist
#else
            s.q.dispatch(s.k.attn_chunk_lanes, vm::AttnChunkLanesKA{{s.qrow, b.kv, chosen, s.apart, s.astat, uint32_t(paired), nh, nchunk, topk}, lane_rows
#endif
#ifdef M5N_V4
                        ,
                        b.v4
#endif
                },
                true, M, nchunk, 1, 256, vm::kLaneChunkLds);
#ifdef M5N_PACKED
            s.q.dispatch(s.k.attn_merge_lanes,
                         vm::AttnMergeLanesKA{{{s.apart, s.astat, s.o_att, 0, nh, nchunk, topk}, s.fxq, s.fxd}, hist},
                         true, nh, M);
#else
            s.q.dispatch(s.k.attn_merge_lanes, vm::AttnMergeLanesKA{{{s.apart, s.astat, s.o_att, 0, nh, nchunk, topk}, s.fxq, s.fxd}, lane_rows}, true, nh, M);
#endif
            return launch(s, o);
        }
        if (moe) stage2(M + up_wgs);
        else s.q.dispatch(s.k.idx_prep, s2.prep, true, M);
        if (select) {
            s.q.dispatch(s.k.idx_score, mk::IdxScoreArgs{b.ikey, s.iqrow, s.iw, s.score, pos, ctx_rows}, true, M, (n + 63) / 64, 1, 64);
            s.q.dispatch(s.k.idx_select, mk::IdxSelectArgs{s.score, s.sel, pos, ctx_rows, topk}, true, M);
        }
        s.q.dispatch(s.k.attn_chunk, mk::AttnChunkArgs{s.qrow, b.kv, s.sel, s.apart, s.astat, pos, nh, nchunk, topk}, true, M, nchunk);
        s.q.dispatch(s.k.attn_merge_fast, vm::AttnMergeQ8KA{{s.apart, s.astat, s.o_att, pos, nh, nchunk, topk}, s.fxq, s.fxd}, true, nh, M);
        launch(s, o);
    }
    void mixer_and_routed_merged(Rank& s, Block& b) {
        const bool moe = b.ffn == 'E', gdp = b.mixer == 'G';
        const uint32_t n = pos + M;
        const bool select = !gdp && n > topk;
        Set t0;
        vm::Stage1KA s1{};
        vm::Stage2KA s2{};
        if (gdp) {
            const uint32_t nh = b.gdp.nh;
            t0.add(gemv_part(0, s.h, {{b.q, s.proj, nh * 768}, {b.k, s.proj + nh * 128, nh * 768},
                                      {b.v, s.proj + nh * 512, nh * 768}, {b.og, s.proj + nh * 704, nh * 768}}, tune.open), false);
            vm::GdpKA a = b.gdp;
            a.proj = reinterpret_cast<uint64_t>(s.proj);
            a.x = reinterpret_cast<uint64_t>(s.h);
            a.out = reinterpret_cast<uint64_t>(s.mixv);
            a.pos = pos;
            a.m = M;
            a.rec = reinterpret_cast<uint64_t>(s.rec);
            s1.gdp = a;
            s1.gdp_wgs = nh * 4;
        } else {
            t0.add(gemv_part(0, s.h, {{b.q, s.q_att, b.q.rows}}, 4), false);
            t0.add(gemv_part(0, s.h, {{b.k, s.kf, mk::kHeadDim}, {b.v, s.vf, mk::kHeadDim}, {b.idx_k, s.ikf, mk::kIdxDim}}, 4), false);
            if (select) t0.add(vm::FmvKA{b.idx_proj, s.h, s.wp, mk::kIdxHeads}, false);
            s1.ln = mk::LayerNormArgs{s.ikf, b.kn_w, b.kn_b, s.ikn, mk::kIdxDim, 1e-6f};
            s1.ln_wgs = M;
            s1.kv = mk::KvAppendArgs{s.kf, s.vf, b.kv, pos};
            s1.q = mk::AttnQArgs{s.q_att, s.qrow};
#ifndef M5N_PACKED
            s1.attn_waves = M * (4 + 2 * (b.q.rows / mk::kHeadDim));
#endif
        }
        if (moe) {
            t0.add(gemv_part(0, s.sc, {{b.lat_down, s.z, vm::kLatentDim}}, tune.lat), false);
            t0.add(vm::FmvKA{b.gate, s.sc, s.lg, vm::kExpertCount}, b.gate_bf16);
            s1.router = M == 1 ? mk::RouterArgs{s.lg, b.bias, s.ids, s.rw, 3.16f, s.items, s.tokref, s.nitems}
                               : mk::RouterArgs{s.lg, b.bias, s.ids, s.rw, 3.16f, nullptr, nullptr, nullptr};
            s1.plan = mk::PlanArgs{s.ids, s.items, s.tokref, s.nitems, M};
            s1.quant = mk::QuantArgs{s.z, s.zq, s.zs, vm::kLatentDim, 0, 1};
            s1.moe_waves = M == 1 ? 1 + vm::kLatentDim / 64 : M * (vm::kLatentDim / 64);
        }
        launch(s, true, t0);
        if (select) s.q.dispatch(s.k.layernorm, mk::LayerNormArgs{s.h, b.qn_w, b.qn_b, s.xn, D, 1e-6f}, true, M);
#ifdef M5N_PACKED
        // Keep Q8-only subgroups out of the stock fused scalar kernels.
        if (!gdp) {
            s.q.dispatch(s.k.kv_append,s1.kv,!select,4,M,1,64);
            s.q.dispatch(s.k.attn_q,s1.q,false,2,M*(b.q.rows/mk::kHeadDim),1,64);
        }
#endif
        s.q.dispatch(M > 1 ? s.k.stage1_m : opt.router_quick1 ? s.k.stage1_quick1 : s.k.stage1, s1, !select,
                     s1.gdp_wgs + s1.ln_wgs + (M > 1 && moe) + (s1.moe_waves + s1.attn_waves + 3) / 4);
        if (select) gemv(s, true, s.xn, {{b.idx_q, s.iqf, mk::kIdxHeads * mk::kIdxDim}});
        const uint32_t items = mk::item_capacity(M), up_wgs = moe ? items * ((b.hs + 63) / 64) : 0;
        const mk::UpArgs up{b.w1, b.stride, s.items, s.nitems, s.zq, s.zs, s.mh, s.hsc, b.hs};
        const mk::DownArgs down{b.w2, b.stride, s.items, s.nitems, s.mh, s.hsc, s.mpart, b.hs, down_chunks()};
        const auto experts_down = [&](bool bar) {
            if (moe) s.q.dispatch(s.k.down, down, bar, items, vm::kLatentDim / 64, down_chunks());
        };
        if (gdp) {
            const uint64_t norm = s1.gdp.o_norm;
            const std::vector<Seg> o{{b.o, s.u, D}};
            if (b.o.packed) {
                FastSet output(M, 2);
                output.add(b.o, s.mixv, nullptr, s.u, D, vm::kSegHNorm).o_norm = reinterpret_cast<const float*>(norm);
                launch(s, output);
                if (moe) s.q.dispatch(s.k.up, up, false, items, (b.hs + 63) / 64);
                return moe && !overlaps(b) ? experts_down(true) : void();
            }
            if (!moe) return gemv(s, true, s.mixv, o, 4, norm);
            const GemvPart g = gemv_part(0, s.mixv, o, tune.out);
            s2.o = g.a;
            s2.o_norm = norm;
            s2.up = up;
            s2.o_wgs = g.wgs;
            s2.items = items;
            s.q.dispatch(M > 1 ? s.k.stage2_m : s.k.stage2, s2, true, g.wgs + (kCompact ? 0 : up_wgs), 1, 1, 256, g.lds);
            if (kCompact) s.q.dispatch(s.k.up, up, false, items, (b.hs + 63) / 64);
            return overlaps(b) ? void() : experts_down(true);
        }
        const uint32_t nh = b.q.rows / mk::kHeadDim, nchunk = (std::min(n, topk) + mk::kChunk - 1) / mk::kChunk;
        const mk::IdxPrepArgs prep{s.ikn, s.iqf, s.wp, b.ikey, s.iqrow, s.iw, pos};
        if (moe) {
            s2.prep = prep;
#ifdef M5N_PACKED
            s.q.dispatch(s.k.idx_prep,prep,true,M);
            s2.prep_wgs = 0;
#else
            s2.prep_wgs = M;
#endif
            s2.up = up;
            s2.items = items;
#ifdef M5N_PACKED
            s.q.dispatch(s.k.up, up, true, items, (b.hs + 63) / 64);
#else
            s.q.dispatch(M > 1 ? s.k.stage2_m : s.k.stage2, s2, true, s2.prep_wgs + up_wgs);
#endif
        } else {
            s.q.dispatch(s.k.idx_prep, prep, true, M);
        }
        if (select) {
            s.q.dispatch(s.k.idx_score, mk::IdxScoreArgs{b.ikey, s.iqrow, s.iw, s.score, pos, ctx_rows}, true, M, (n + 63) / 64, 1, 64);
            s.q.dispatch(s.k.idx_select, mk::IdxSelectArgs{s.score, s.sel, pos, ctx_rows, topk}, true, M);
        }
        const mk::AttnChunkArgs chunk{s.qrow, b.kv, s.sel, s.apart, s.astat, pos, nh, nchunk, topk};
        if (!kCompact && moe && attn_down && tune.down == 1 && M == 1) {
            s.q.dispatch(s.k.attn_down, vm::AttnDownKA{chunk, down, items}, true, nchunk + items * (vm::kLatentDim / 64));
        } else {
            s.q.dispatch(s.k.attn_chunk, chunk, true, M, nchunk);
            experts_down(false);
        }
        s.q.dispatch(s.k.attn_merge, mk::AttnMergeArgs{s.apart, s.astat, s.o_att, pos, nh, nchunk, topk}, true, nh, M);
        gemv(s, true, s.o_att, {{b.o, s.u, D}});
    }

    void mixer_and_routed(Rank& s, Block& b) {
        if (fast_m()) return mixer_and_routed_fast(s, b);
        if (merged()) return mixer_and_routed_merged(s, b);
        if (!legacy) die("the unmerged path (merge or merge_m off, --legacy-prefill) needs --legacy-kernels and a LEGACY=1 build");
        Levels lv;
        if (b.mixer == 'G') {
            const uint32_t nh = b.gdp.nh;
            mv(lv, 0, s, s.h, {{b.q, s.proj, nh * 768}, {b.k, s.proj + nh * 128, nh * 768},
                                 {b.v, s.proj + nh * 512, nh * 768}, {b.og, s.proj + nh * 704, nh * 768}}, 7);
            vm::GdpKA a = b.gdp;
            a.proj = reinterpret_cast<uint64_t>(s.proj);
            a.x = reinterpret_cast<uint64_t>(s.h);
            a.out = reinterpret_cast<uint64_t>(s.mixv);
            a.pos = pos;
            a.m = M;
            a.rec = reinterpret_cast<uint64_t>(s.rec);
            if (M <= ops::kGemvQ8FusedMaxM) {  // step4 leaves the per-head RMSNorm to the wo GEMV
                lv.at(1, kernel(s, s.k.gdp, a, nh, 4));
                lv.at(2, [this, &s, o = b.o, norm = a.o_norm](bool bar) { gemv(s, bar, s.mixv, {{o, s.u, D}}, 4, norm); });
            } else {
                lv.at(1, kernel(s, s.k.gdp_prep, a, nh, M));
                lv.at(2, kernel(s, s.k.gdp_recur, a, nh));
                lv.at(3, kernel(s, s.k.gdp_finish, a, nh, M));
                mv(lv, 4, s, s.mixv, {{b.o, s.u, D}});
            }
        } else {
            sparse_attention(s, b, lv);
        }
        if (b.ffn == 'E') {
            const uint32_t items = mk::item_capacity(M);
            fmv(s, lv, b.gate, s.sc, s.lg, vm::kExpertCount, b.gate_bf16);
            mv(lv, 0, s, s.sc, {{b.lat_down, s.z, vm::kLatentDim}});
            const mk::RouterArgs ra = M == 1 ? mk::RouterArgs{s.lg, b.bias, s.ids, s.rw, 3.16f, s.items, s.tokref, s.nitems}
                                             : mk::RouterArgs{s.lg, b.bias, s.ids, s.rw, 3.16f, nullptr, nullptr, nullptr};
            lv.at(1, kernel(s, s.k.router, ra, M, 1, 1, 64));
            lv.at(1, kernel(s, s.k.quant, mk::QuantArgs{s.z, s.zq, s.zs, vm::kLatentDim, 0, 1}, vm::kLatentDim / 64,
                            M, 1, 64));
            size_t at = 2;
            if (M > 1) lv.at(at++, kernel(s, s.k.plan, mk::PlanArgs{s.ids, s.items, s.tokref, s.nitems, M}, 1));
            lv.at(at++, kernel(s, s.k.up,
                               mk::UpArgs{b.w1, b.stride, s.items, s.nitems, s.zq, s.zs, s.mh, s.hsc, b.hs}, items,
                               (b.hs + 63) / 64));
            lv.at(at++, kernel(s, s.k.down,
                               mk::DownArgs{b.w2, b.stride, s.items, s.nitems, s.mh, s.hsc, s.mpart, b.hs, kChunk},
                               items, vm::kLatentDim / 64, kChunk));
            if (M > 1)  // one token: the exchange kernel sums the experts itself
            // latent partial [M][768] rides in s.u behind the mixer partial [M][D]
            lv.at(at, kernel(s, s.k.reduce, mk::ReduceArgs{s.mpart, s.tokref, s.rw, s.u + size_t(M) * D, kChunk},
                             vm::kLatentDim / 64, M, 1, 64));
        }
        emit(s, lv);
    }

    void flush() {
        for (auto& s : r) s.q.submit();
        join();
    }
    // Waits for the three queues. A failure is reported only when none of them can still be writing to a peer.
    void join() {
        std::string late;
        for (uint32_t k = 0; k < R; ++k)
            if (!r[k].q.finished(late.empty() ? 10 : 20)) late += " " + std::to_string(k);
        if (!late.empty())  // the first late rank was only given its own deadline: check all of them again
            for (uint32_t k = 0; k < R; ++k)
                if (!r[k].q.finished(5)) late += " (" + std::to_string(k) + " still running)";
        if (!late.empty())  // stop the queues first: the process must not exit while a kernel can still write to a peer
            for (auto& s : r)
                if (hsa_queue_inactivate(s.q.q) != HSA_STATUS_SUCCESS) late += " (a queue did not stop)";
        bool lost = false;
        for (auto& s : r) lost |= *s.status != 0;
        if (!late.empty()) die("queue timed out on rank" + late + (lost ? " after a lost all-reduce" : ""));
        if (lost) die("all-reduce timed out (all queues drained)");
        for (auto& s : r) s.q.wait();
    }
    vm::ArPrefillKA make_ar_ka(uint32_t k, float* x, uint32_t count, uint32_t seq_id, uint32_t ntiles) {
        vm::ArPrefillKA a{};
        a.x = x;
        for (uint32_t p = 0; p < R; ++p) { a.inbox[p] = r[p].ar_inbox; a.flags[p] = r[p].ar_flags; }
        a.status = r[k].status;
        a.me = k;
        a.slow_rank = slow_rank;
        a.count = count;
        a.seq = seq_id;
        a.ntiles = ntiles;
        return a;
    }
    static vm::WriteMixQ8KA::ReadQ8 read_q8(const Gates& g, const float* gamma, float* out_f, int8_t* out_q, float* out_s) {
        return {gamma, out_f, out_q, out_s, {g.g[0], g.g[1], g.g[2]}, 0u};
    }
    void write_mix_q8(Rank& s, bool bar, const Write* w, const float* u, const float* u2,
                      std::initializer_list<vm::WriteMixQ8KA::ReadQ8> reads) {
        vm::WriteMixQ8KA a{};
        a.s = s.S; a.u = u; a.u2 = u2;
        if (w)
            for (int i = 0; i < 3; ++i) { a.keep[i] = w->keep[i]; a.write[i] = w->write[i]; }
        a.eps = 1e-5f; a.dim = D;
        for (const auto& rd : reads) a.read[a.nreads++] = rd;
        s.q.dispatch(s.k.write_mix_q8, a, bar, M, 1, 1, 1024);
    }
    void open_reads_q8(Rank& s, bool bar, const Write* w, const float* u, uint32_t i) {
        if (i == nblocks) {
            write_mix_q8(s, bar, w, u, nullptr, {read_q8(head, s.head_norm, head_in(s), nullptr, nullptr)});
            return;
        }
        Block& n = s.blocks[i];
        // GDP gates & sparse attn idx_proj/layernorm need FP32 s.h; router GEMM needs FP32 s.sc.
        if (n.ffn == 'E')
            write_mix_q8(s, bar, w, u, nullptr,
                         {read_q8(n.attn_read, n.attn_norm, s.h, s.phq, s.phs),
                          read_q8(n.moe_read, n.pre_exp_norm, s.sc, s.pscq, s.pscs)});
        else
            write_mix_q8(s, bar, w, u, nullptr, {read_q8(n.attn_read, n.attn_norm, s.h, s.phq, s.phs)});
    }
    void ar_rsag_writemix_open(float* Rank::* buf, uint32_t block_idx, bool is_ffn_write, bool write_back_u) {
        const uint32_t seq1 = seq_p + 1u;
        seq_p += 2u;
        const uint32_t ntiles = (M == 1u) ? 1u : std::min<uint32_t>(8u, M & ~1u);
        for (uint32_t k = 0; k < R; ++k) {
            Rank& s = r[k];
            const Block& cur = s.blocks[block_idx];
            const Write& w = is_ffn_write ? cur.ffn_write : cur.attn_write;
            vm::ArRsagWriteMixKA ka{};
            ka.ar = make_ar_ka(k, s.*buf, M * D, seq1, ntiles);
            ka.wm.s = s.S;
            ka.wm.u = write_back_u ? (s.*buf) : nullptr;
            for (int j = 0; j < 3; ++j) { ka.wm.keep[j] = w.keep[j]; ka.wm.write[j] = w.write[j]; }
            ka.wm.eps = 1e-5f;
            ka.wm.dim = D;
            const uint32_t nxt_i = block_idx + 1u;
            if (nxt_i == nblocks) {
                ka.wm.nreads = 1u;
                ka.wm.read[0] = read_q8(head, s.head_norm, head_in(s), nullptr, nullptr);
            } else {
                const Block& nxt = s.blocks[nxt_i];
                if (nxt.ffn == 'E') {
                    ka.wm.nreads = 2u;
                    ka.wm.read[0] = read_q8(nxt.attn_read, nxt.attn_norm, s.h, s.phq, s.phs);
                    ka.wm.read[1] = read_q8(nxt.moe_read, nxt.pre_exp_norm, s.sc, s.pscq, s.pscs);
                } else {
                    ka.wm.nreads = 1u;
                    ka.wm.read[0] = read_q8(nxt.attn_read, nxt.attn_norm, s.h, s.phq, s.phs);
                }
            }
            ka.M = M;
            s.q.dispatch(s.k.ar_rsag_writemix_q8, ka, true, ntiles, 1u, 1u, 384u, 0u, ar_system);
        }
    }
    void ar_rsag_writemix_ffn(float* Rank::* buf, uint32_t block_idx, bool dumping) {
        const uint32_t seq1 = seq_p + 1u;
        seq_p += 2u;
        const uint32_t ntiles = (M == 1u) ? 1u : std::min<uint32_t>(8u, M & ~1u);
        for (uint32_t k = 0; k < R; ++k) {
            Rank& s = r[k];
            const Block& b = s.blocks[block_idx];
            vm::ArRsagWriteMixKA ka{};
            ka.ar = make_ar_ka(k, s.*buf, M * D, seq1, ntiles);
            ka.wm.s = s.S;
            ka.wm.u = dumping ? (s.*buf) : nullptr;
            for (int j = 0; j < 3; ++j) { ka.wm.keep[j] = b.attn_write.keep[j]; ka.wm.write[j] = b.attn_write.write[j]; }
            ka.wm.eps = 1e-5f;
            ka.wm.dim = D;
            ka.wm.nreads = 1u;
            ka.wm.read[0] = read_q8(b.ffn_read, b.ffn_norm, dumping ? s.h2 : nullptr, s.ph2q, s.ph2s);
            ka.M = M;
            s.q.dispatch(s.k.ar_rsag_writemix_q8, ka, true, ntiles, 1u, 1u, 384u, 0u, ar_system);
        }
    }

    // Prefill block (kPrefillMinM <= M <= kMaxChunk, strictly <= 32x32 GEMM tiles). It leaves the same state as the decode
    // blocks: GDP state and conv rings, KV and indexer-key rows, and the final hidden rows in head_in().
    //   - Coalesced BK=128 32x32/16x32 Q8 GEMM + concatenated qkvo/qkvik/down_lat
    //   - 8-WG/head parallel GDP recur8 + batched gates/prep/finish_q8
    //   - Split-K=4 tiled BF16/F32 router GEMM
    //   - Split-phase FP16 BAR0 overlap on MoE blocks (hides u_mix behind MoE, u_lat behind write_mix+shared_up)
    //   - 50/0/50 asymmetric FP16 RS+AG on exposed collectives
    void run_block_prefill(uint32_t index, const std::string& tag) {
        const bool dumping = !dump.empty() && !tag.empty();
        const Block& first = r[0].blocks[index];
        const bool moe = first.ffn == 'E', ffn = first.ffn != '.';
        const size_t rows = M;
        if (dumping) {
            flush();
            tap(tag + "mixer_in", get(r[0].h, rows * D), M);
        }

        // ---- 1. Mixer (produces s.u[M][3072] partial) ----
        for (uint32_t k = 0; k < R; ++k) {
            Rank& s = r[k];
            Block& b = s.blocks[index];
            if (b.mixer == 'G') {
                const uint32_t nh = b.gdp.nh;
                gemm_q8(s, true, b.qkvo, s.phq, s.phs, s.proj, nullptr, D, nh * 768u, 0u, false);
                vm::GdpKA a = b.gdp;
                a.proj = reinterpret_cast<uint64_t>(s.proj);
                a.x = reinterpret_cast<uint64_t>(s.h);
                a.out = reinterpret_cast<uint64_t>(s.mixv);
                a.pos = pos;
                a.m = M;
                a.rec = reinterpret_cast<uint64_t>(s.rec);
                struct GdpAbKA { vm::GdpKA g; float* ab; };
                struct GdpFinKA { vm::GdpKA g; int8_t* xq; float* xs; };
                s.q.dispatch(s.k.gdp_gates_v2, GdpAbKA{a, s.gdp_ab}, true, nh, 4u, (M + 1u) / 2u, 64u);
                s.q.dispatch(s.k.gdp_prep_fast, GdpAbKA{a, s.gdp_ab}, true, nh, M, 1u, 256u);
                s.q.dispatch(s.k.gdp_recur16, a, true, nh, 16u, 1u, 64u);
                s.q.dispatch(s.k.gdp_finish_q8, GdpFinKA{a, s.mixq, s.mixs}, true, nh, M, 1u, 64u);
                gemm_q8(s, true, b.o, s.mixq, s.mixs, s.u, nullptr, nh * 64u, D, 0u, false);
            } else {
                const uint32_t nh = b.q.rows / mk::kHeadDim, n = pos + M;
                const uint32_t chunk_keys = (std::min(n, topk) <= 1024u) ? 128u : 256u;
                const uint32_t nchunk = (std::min(n, topk) + chunk_keys - 1u) / chunk_keys;
                const uint32_t qkvik_stride = nh * mk::kHeadDim + 640u;
                gemm_q8(s, true, b.qkvik, s.phq, s.phs, s.qkvik_out, nullptr, D, qkvik_stride, 0u, false);
                struct PrepQkvikKA {
                    const float* qkvik; const float* kn_w; const float* kn_b;
                    uint8_t* qrow; uint8_t* kv; uint8_t* ikey;
                    uint32_t pos; uint32_t nh; uint32_t stride;
                };
                s.q.dispatch(s.k.sattn_prep_qkvik,
                             PrepQkvikKA{s.qkvik_out, b.kn_w, b.kn_b, s.qrow, b.kv, b.ikey, pos, nh, qkvik_stride},
                             true, 2u * nh + 5u, M, 1u, 64u);
                bool coarse_prefill=false;
#ifdef M5N_PACKED
                coarse_prefill=fast_read && pos>=65536 && topk==2048;
#endif
                if (n > topk
#ifdef M5N_PACKED
                    && !(coarse_prefill && b.reuse_previous)
#endif
                ) {
                    struct LnQ8KA { mk::LayerNormArgs ln; int8_t* q; float* sc; };
                    s.q.dispatch(s.k.layernorm_q8,
                                 LnQ8KA{mk::LayerNormArgs{s.h, b.qn_w, b.qn_b, s.xn, D, 1e-6f}, s.xnq, s.xns},
                                 true, M, 1u, 1u, 1024u);
                    gemm_q8(s, true, b.idx_q, s.xnq, s.xns, s.iqf, nullptr, D, mk::kIdxHeads * mk::kIdxDim, 0u, true);
                    s.q.dispatch(s.k.fmv, vm::FmvKA{b.idx_proj, s.h, s.wp, mk::kIdxHeads}, true, 1u, M, 1u, 256u);
                    struct IdxPrepQKA { const float* q; const float* wp; uint8_t* iq; float* iw; };
                    s.q.dispatch(s.k.idx_prep_q, IdxPrepQKA{s.iqf, s.wp, s.iqrow, s.iw}, true, M, 1u, 1u, 256u);
#ifdef M5N_PACKED
                    if(coarse_prefill){
                        vm::LaneRows span{};
                        span.lane_rows=pos;span.m=M;
                        coarse_scan(s,b,span);
                    } else {
#endif
                    struct IdxScoreBatchKA { mk::IdxScoreArgs s; uint32_t M; };
                    s.q.dispatch(s.k.idx_score_batch,
                                 IdxScoreBatchKA{mk::IdxScoreArgs{b.ikey, s.iqrow, s.iw, s.score, pos, ctx_rows}, M},
                                 true, (n + 63u) / 64u, 1u, 1u, 256u);
#ifdef M5N_PACKED
                    if(pos>=32768 && ctx_rows<=262144) {
                        vm::LaneRows span{};
                        span.m=M;
                        span.lane_rows=pos;
                        for(uint32_t pass=0;pass<=5;++pass) {
                            const vm::IdxSelectLanesKA arg{{s.score,s.sel,pass,ctx_rows,topk},span};
                            s.q.dispatch(s.k.radix_slab,arg,true,M,64);
                            if(pass<5) s.q.dispatch(s.k.radix_merge,arg,true,M);
                        }
                    } else
#endif
                    s.q.dispatch(s.k.idx_select, mk::IdxSelectArgs{s.score, s.sel, pos, ctx_rows, topk},
                                 true, M, 1u, 1u, 256u);
#ifdef M5N_PACKED
                    }
#endif
                }
                struct AttnChunkFastKA { mk::AttnChunkArgs a; uint32_t chunk_keys; };
                s.q.dispatch(s.k.attn_chunk_fast,
                             AttnChunkFastKA{mk::AttnChunkArgs{s.qrow, b.kv, s.sel, s.apart, s.astat, pos, nh, nchunk, topk}, chunk_keys},
                             true, M, nchunk, 1u, 384u);
                struct AttnMergeQ8KA { mk::AttnMergeArgs a; uint32_t chunk_keys; int8_t* out_q; float* out_s; };
                s.q.dispatch(s.k.attn_merge_q8,
                             AttnMergeQ8KA{mk::AttnMergeArgs{s.apart, s.astat, s.o_att, pos, nh, nchunk, topk}, chunk_keys, s.mixq, s.mixs},
                             true, nh, M, 1u, 256u);
                gemm_q8(s, true, b.o, s.mixq, s.mixs, s.u, nullptr, nh * mk::kHeadDim, D, 0u, false);
            }
        }

        // ---- 2. Non-MoE blocks (Dense FFN or Mixer-only): Fused RS+AG + WriteMixQ8 ----
        if (!moe) {
            if (!ffn) {
                ar_rsag_writemix_open(&Rank::u, index, false, dumping);
                if (dumping) {
                    flush();
                    tap(tag + "mixer_out", get(r[0].u, rows * D), M);
                    tap(tag + "streams", get(r[0].S, rows * 3 * D), M);
                }
                return;
            }
            ar_rsag_writemix_ffn(&Rank::u, index, dumping);  // fused X1 RS+AG + attn_write + ffn_read Q8
            if (dumping) {
                flush();
                tap(tag + "mixer_out", get(r[0].u, rows * D), M);
            }
            for (auto& s : r) {
                Block& b = s.blocks[index];
                gemm_q8(s, true, b.up, s.ph2q, s.ph2s, s.hidq, s.hids, D, b.up.rows, 1u, false);  // fused crelu2+Q8
                gemm_q8(s, true, b.down, s.hidq, s.hids, s.part, nullptr, b.up.rows, D, 0u, false);
            }
            ar_rsag_writemix_open(&Rank::part, index, true, dumping);  // fused X2 RS+AG + ffn_write + next open_reads Q8
            if (dumping) {
                flush();
                tap(tag + "ffn_in", get(r[0].h2, rows * D), M);
                tap(tag + "ffn_out", get(r[0].part, rows * D), M);
                tap(tag + "streams", get(r[0].S, rows * 3 * D), M);
            }
            return;
        }

        // ---- 3. MoE blocks (28 blocks): Wave 4 Tile-Level Persistent MoE + Overlapped BAR0 Push + Fused X2 RS+AG ----
        const uint32_t seq_mix = ++seq_p;
        const uint32_t seq_lat = ++seq_p;
        const uint32_t mix_push_tiles = std::min<uint32_t>(M, 8u);
        const uint32_t lat_push_tiles = std::min<uint32_t>(M, vm::kPArMaxTiles);

        for (uint32_t k = 0; k < R; ++k) {
            Rank& s = r[k];
            Block& b = s.blocks[index];

            // 3a. Routed MoE setup: VGPR-prefetched Split-K=4 router -> topk -> Split-K lat_down -> descending parallel plan.
            s.q.dispatch(b.gate_bf16 ? (opt.pre_router_gemm ? s.k.router_gemm_wide : s.k.router_gemm_bf16) : s.k.router_gemm_f32,
                         vm::RouterGemmKA{b.gate, s.sc, s.lg_part, vm::kExpertCount, D, M, 0u},
                         true, (M + 31u) / 32u, vm::kExpertCount / 16u, 4u, 128u);
            struct RouterSk4KA { mk::RouterArgs r; uint32_t M; };
            s.q.dispatch(s.k.router_sk4,
                         RouterSk4KA{mk::RouterArgs{s.lg_part, b.bias, s.ids, s.rw, 3.16f, nullptr, nullptr, nullptr}, M},
                         true, M, 1u, 1u, 64u);
            if (dumping) {
                gemm_q8(s, true, b.lat_down, s.pscq, s.pscs, s.z, nullptr, D, vm::kLatentDim, 0u, true);
                s.q.dispatch(s.k.quant, mk::QuantArgs{s.z, s.zq, s.zs, vm::kLatentDim, 0u, 1u},
                             true, vm::kLatentDim / 64u, M, 1u, 64u);
            } else {
                gemm_q8(s, true, b.lat_down, s.pscq, s.pscs, s.zq, s.zs, D, vm::kLatentDim, 2u, true);  // fused splitQ8!
            }
            s.q.dispatch(s.k.router_plan_fast,
                         vm::PlanPrefillKA{s.ids, s.pitems, s.tokref, s.pmeta, M, 0u},
                         true, 1u, 1u, 1u, 256u);

            // 3b. Wave 4 tile-level persistent scalar-SRD MXFP4 MoE (300 resident WGs = 5 WGs/CU x 60 CUs, 0 tail wave!).
            const vm::MoeUpPrefillKA up_ka{b.w1, b.stride, s.pitems, s.pmeta, s.zq, s.zs, s.pmh, s.phsc, b.hs, 0u};
            const vm::MoeUpPushKA up_push_ka{up_ka, make_ar_ka(k, s.u, uint32_t(rows * D), seq_mix, mix_push_tiles), M, mix_push_tiles};
            s.q.dispatch(s.k.moe_up_p01_push, up_push_ka, true, 300u, 1u, 1u, 256u, 0u, ar_system);
            s.q.dispatch(s.k.moe_up_b2, up_ka, false, 300u, 1u, 1u, 256u);
            const vm::MoeDownPrefillKA dn_ka{b.w2, b.stride, s.pitems, s.pmeta, s.pmh, s.phsc, s.pmpart, b.hs, 0u};
            s.q.dispatch(s.k.moe_down_p01, dn_ka, true, 300u, 1u, 1u, 256u);
            s.q.dispatch(s.k.moe_down_b2, dn_ka, false, 300u, 1u, 1u, 256u);

            // 3c. Fused MoE top-10 reduce (nchunk=1) + non-blocking FP16 BAR0 push of u_lat[M][768]!
            s.q.dispatch(s.k.moe_reduce_push_f16,
                         vm::MoeReducePushKA{make_ar_ka(k, s.u + rows * D, uint32_t(rows * vm::kLatentDim), seq_lat, lat_push_tiles),
                                             s.pmpart, s.tokref, s.rw, M, 0u},
                         true, lat_push_tiles, 1u, 1u, 256u, 0u, ar_system);

            // 3d. Recv u_mix (already arrived!) + fused write_mix + Q8 quant -> s.ph2q, s.ph2s
            vm::ArRecvWriteMixKA rwm{};
            rwm.ar = make_ar_ka(k, s.u, uint32_t(rows * D), seq_mix, mix_push_tiles);
            rwm.wm.s = s.S;
            rwm.wm.u = dumping ? s.u : nullptr;
            for (int j = 0; j < 3; ++j) { rwm.wm.keep[j] = b.attn_write.keep[j]; rwm.wm.write[j] = b.attn_write.write[j]; }
            rwm.wm.eps = 1e-5f;
            rwm.wm.dim = D;
            rwm.wm.nreads = 1u;
            rwm.wm.read[0] = read_q8(b.ffn_read, b.ffn_norm, dumping ? s.h2 : nullptr, s.ph2q, s.ph2s);
            rwm.M = M;
            s.q.dispatch(s.k.ar_recv_writemix_q8, rwm, true, M, 1u, 1u, 1024u, 0u, ar_system);

            // 3e. Shared expert up GEMM (fused crelu2 + Q8 into cols [0..hs) of [M][hs+256]), overlaps u_lat PCIe!
            const uint32_t fused_k = b.hs + vm::kLatentDim / R;
            gemm_q8(s, true, b.up, s.ph2q, s.ph2s, s.hidq, s.hids, D, fused_k, 1u, true);

            // 3f. Recv u_lat (already arrived!) + RMSNorm + 256-col shard Q8 into cols [hs..hs+256) of [M][hs+256]!
            vm::ArRecvLatNormQ8KA rln{};
            rln.ar = make_ar_ka(k, s.u + rows * D, uint32_t(rows * vm::kLatentDim), seq_lat, lat_push_tiles);
            rln.gamma = b.routed_norm;
            rln.out_f = dumping ? s.latn : nullptr;
            rln.out_q = s.hidq;
            rln.out_s = s.hids;
            rln.M = M;
            rln.src_col = k * (vm::kLatentDim / R);
            rln.dst_col = b.hs;
            rln.out_stride = fused_k;
            rln.eps = 1e-5f;
            s.q.dispatch(s.k.ar_recv_latnorm_q8, rln, true, M, 1u, 1u, 256u, 0u, ar_system);

            // 3g. Fused [shared_down | sharded_lat_up] GEMM -> s.part[M][3072]!
            gemm_q8(s, true, b.down_lat, s.hidq, s.hids, s.part, nullptr, fused_k, D, 0u, false);
        }

        // 3h. Fused exposed X2 RS+AG + ffn_write + next block open_reads Q8!
        ar_rsag_writemix_open(&Rank::part, index, true, dumping);
        if (dumping) {
            flush();
            tap(tag + "mixer_out", get(r[0].u, rows * D), M);
            tap(tag + "ffn_in", get(r[0].h2, rows * D), M);
            std::vector<int32_t> iv(rows * 10);
            sys.from_device(iv.data(), r[0].ids, iv.size() * 4);
            tap(tag + "router_ids", std::vector<float>(iv.begin(), iv.end()), M);
            tap(tag + "moe_latent_in", get(r[0].z, rows * vm::kLatentDim), M);
            tap(tag + "moe_latent_sum", get(r[0].u + rows * D, rows * vm::kLatentDim), M);
            tap(tag + "ffn_out", get(r[0].part, rows * D), M);
            tap(tag + "streams", get(r[0].S, rows * 3 * D), M);
        }
    }
    // ---- taps (dump mode only: each one drains the queues) ----
    void tap(const std::string& name, const std::vector<float>& v, uint32_t rows) {
        auto& t = taps[name];
        t.first = v.size() / rows;
        t.second.insert(t.second.end(), v.begin(), v.end());
    }
    std::vector<float> get(const float* p, size_t n) {
        std::vector<float> v(n);
        sys.from_device(v.data(), p, n * 4);
        return v;
    }

    // One block over the M rows whose reads (s.h, s.sc) are already in place. index < 0: the MTP block, after which
    // the caller applies its own head norm; else block `index`, ending with the reads of the next one.
    void run_block(int index, const std::string& tag) {
        auto blk = [index](Rank& s) -> Block& { return index < 0 ? s.mtp : s.blocks[uint32_t(index)]; };
        const bool dumping = !dump.empty() && !tag.empty();
        const Block& first = blk(r[0]);
        const bool moe = first.ffn == 'E', ffn = first.ffn != '.';
        const size_t rows = M;
        if (dumping) {  // before this block's writes: a block without FFN reuses s.h for the next block
            flush();
            tap(tag + "mixer_in", get(r[0].h, rows * D), M);
        }
        for (auto& s : r) mixer_and_routed(s, blk(s));
        const bool fast = fast_m(), over = fast ? moe : overlaps(first);
        if (over) {
            fast ? exchange_overlapped_fast(blk) : exchange_overlapped(blk);
        } else if (merged()) {  // X1 with the write and the next reads
            exchange_mix(&Rank::u, [&](Rank& s) {
                Block& b = blk(s);
                return ffn ? mix_args(s, &b.attn_write, s.u, nullptr, {read_of(b.ffn_read, b.ffn_norm, s.h2)})
                           : open_args(s, &b.attn_write, s.u, nullptr, uint32_t(index + 1));
            }, moe ? std::function<mk::NormArgs(Rank&)>([&](Rank& s) {
                return mk::NormArgs{nullptr, blk(s).routed_norm, s.hid2 + blk(s).hs, 1, 1, 1e-5f};
            }) : nullptr);
        } else {
            allreduce(&Rank::u, uint32_t(rows * (moe ? D + vm::kLatentDim : D)), moe && M == 1);  // X1
            for (auto& s : r) {
                Block& b = blk(s);
                if (moe)
                    s.q.dispatch(s.k.norm, mk::NormArgs{s.u + rows * D, b.routed_norm, s.latn, 1, M, 1e-5f}, true, M);
                if (ffn)
                    write_mix(s, !moe, &b.attn_write, s.u, nullptr, {read_of(b.ffn_read, b.ffn_norm, s.h2)});
                else
                    open_reads(s, true, &b.attn_write, s.u, nullptr, uint32_t(index + 1));
            }
        }
        if (dumping) {
            flush();
            tap(tag + "mixer_out", get(r[0].u, rows * D), M);
        }
        if (ffn) {
            for (auto& s : r) {
                Block& b = blk(s);
                if (fast) {
                    const Mat& down = moe ? b.down_lat : b.down;
                    if (!over) {  // dense: 32 rows per group, so that a group stores whole Q8 blocks
                        FastSet t(M, 8);
                        vm::FastSeg& up = t.add(b.up, q8_of(s.h2), nullptr, s.hid2, down.cols, vm::kSegCrelu2 | vm::kSegQ8Out);
                        up.y_xq = s.fxq, up.y_xd = s.fxd, up.y_q_cols = down.cols;
                        launch(s, t);
                    }
                    FastSet t(M, 2);
                    t.add(down, s.fxq, s.fxd, s.part, D);
                    launch(s, t);
                    continue;
                }
                if (merged()) {
                    // The routed experts' latent sits behind the shared hidden values, so one product maps both back.
                    if (!over) {
                        Set t;
                        t.add(gemv_part(0, s.h2, {{b.up, s.hid2, b.up.rows + (moe ? kLatShare : 0)}}, tune.up), true);
                        launch(s, true, t);
                    }
                    Set t;
                    t.add(gemv_part(0, s.hid2, {{moe ? b.down_lat : b.down, s.part, D}}, tune.ffn_down), false);
                    launch(s, true, t);
                    continue;
                }
                if (moe) gemv(s, true, s.latn, {{b.lat_up, s.latup, D}});
                if (M < kGemmMinM) {  // activation applied where the product is written
                    gemv(s, !moe, s.h2, {{b.up, s.hid2, b.up.rows}}, 4, 0, true);
                    gemv(s, true, s.hid2, {{b.down, s.part, D}});
                    continue;
                }
                gemv(s, !moe, s.h2, {{b.up, s.hid, b.up.rows}});
                s.q.dispatch(s.k.act, vm::ActKA{s.hid, s.hid2, b.up.rows * M}, true, (b.up.rows * M + 255) / 256);
                gemv(s, true, s.hid2, {{b.down, s.part, D}});
            }
            if (merged())
                exchange_mix(&Rank::part, [&](Rank& s) {
                    Block& b = blk(s);
                    const float* lat = nullptr;  // already in part
                    return index < 0 ? mix_args(s, &b.ffn_write, s.part, lat, {}) : open_args(s, &b.ffn_write, s.part, lat, uint32_t(index + 1));
                });
            else
                allreduce(&Rank::part, uint32_t(rows * D));  // X2
            if (dumping) {
                flush();
                tap(tag + "ffn_in", get(r[0].h2, rows * D), M);
                auto sum = get(r[0].part, rows * D);
                if (moe) {
                    std::vector<int32_t> iv(rows * 10);
                    sys.from_device(iv.data(), r[0].ids, iv.size() * 4);
                    tap(tag + "router_ids", std::vector<float>(iv.begin(), iv.end()), M);
                    tap(tag + "moe_latent_in", get(r[0].z, rows * vm::kLatentDim), M);
                    tap(tag + "moe_latent_sum", get(r[0].u + rows * D, rows * vm::kLatentDim), M);
                    if (!merged()) {
                        const auto lu = get(r[0].latup, rows * D);
                        for (size_t j = 0; j < sum.size(); ++j) sum[j] += lu[j];
                    }
                }
                tap(tag + "ffn_out", sum, M);
            }
            if (!merged()) {
                for (auto& s : r) {
                    Block& b = blk(s);
                    if (index < 0)
                        write_mix(s, true, &b.ffn_write, s.part, moe ? s.latup : nullptr, {});
                    else
                        open_reads(s, true, &b.ffn_write, s.part, moe ? s.latup : nullptr, uint32_t(index + 1));
                }
            }
        }
        if (dumping) {
            flush();
            tap(tag + "streams", get(r[0].S, rows * 3 * D), M);
        }
    }

    // Greedy argmax of rows [first, first+rows) of s.h against the full head or the draft shortlist.
    std::vector<int> argmax(uint32_t first, uint32_t rows, bool draft, float* margin) {
        if (draft && screen) {
            if (first || rows != 1) die("draft screen: one row");
            return {screened_argmax(margin)};
        }
        record_argmax(first, rows, draft);
        flush();
        return read_argmax(rows, margin);
    }
    // Best token of the draft state s.h over the whole vocabulary: per card the 1-bit screen picks candidates, whose
    // logits are then those of the full product. margin: best minus second best of these logits, over all cards.
    int screened_argmax(float* margin) {
        uint32_t base = 0;
        for (auto& s : r) {
            s.q.dispatch(s.k.draft_screen, vm::DraftScreenKA{s.wbits, s.wscale, s.h, s.cand, s.out.rows}, true, vm::kDraftScreenWgs);
            s.q.dispatch(s.k.draft_rerank, vm::DraftRerankKA{s.out.q, s.out.d, s.h, s.cand, s.cand_lg}, true, vm::kDraftCands / 4);
            s.q.dispatch(s.k.draft_top2, vm::DraftTop2KA{s.cand, s.cand_lg, s.result, base}, true, 1, 1, 1, 64);
            base += s.out.rows;
        }
        flush();
        return read_screened(0, margin);
    }
    int read_screened(uint32_t at, float* margin) {  // at: first word of the row's result
        float best = -INFINITY, second = -INFINITY;
        uint32_t id = 0xFFFFFFFFu;
        for (auto& s : r)
            for (uint32_t j = 0; j < 2; ++j) {
                float v;
                std::memcpy(&v, &s.result[at + 2 * j], 4);
                if (!(v < 3e38f)) die("non-finite draft logit");
                if (v > best) second = best, best = v, id = s.result[at + 2 * j + 1];  // ranks ascend in token id: a tie keeps the lower
                else second = std::max(second, v);
            }
        if (id >= vm::kVocab) die("draft screen: no candidate");
        if (margin) *margin = best - second;
        return int(id);
    }
    void record_argmax(uint32_t first, uint32_t rows, bool draft) {
        if (rows > vm::kLaneMaxRows) die("argmax: too many rows");
        const uint32_t keep = M;
        const bool fast = !draft && rows > 1 && fast_m();  // the head's input is there in Q8 form
        const uint8_t* xq[R] = {};
        for (uint32_t k = 0; fast && k < R; ++k) xq[k] = q8_of(head_in(r[k])) + size_t(first) * kQ8Row;
        M = rows;
        uint32_t base = 0;
        for (auto& s : r) {
            const Mat& w = draft ? s.out_short : s.out;
            const uint32_t at = draft ? s.short_base : base;
            const float* x = (draft ? s.h : head_in(s)) + size_t(first) * D;
#ifdef M5N_PACKED
            if (w.packed) {
                if (!fast) s.q.dispatch(s.k.quant, mk::QuantArgs{x, s.fxq, s.fxd, D, 0, 0}, true, D / 64, rows, 1, 64);
                unsigned v = rows <= 4 ? 6 : 10;
                const unsigned split = 4;
                unsigned h = 2 + v / 4;
                if (fast && rows >= 8) {
                    const unsigned code = rows == 8 || rows >= 25 || (rows >= 13 && rows <= 16) ? 5
                                          : rows <= 10 || (rows >= 17 && rows <= 20)            ? 17
                                                                                                : 29;
                    v = 44 + code;
                    h = 4 + code / 12;
                }
                FastSet t(rows, 2);
                auto& seg = t.add(w, fast ? (const void*)xq[&s - r] : s.fxq, fast ? nullptr : s.fxd, s.logits, w.rows);
                seg.wg_end = (((w.rows + 63) / 64) * ((rows + h - 1) / h) * split + 3) / 4;
                seg.y_q_cols = (w.rows + 255) / 256;
                seg.y_xd = s.tmp;
                s.q.dispatch(s.sp[v], t.a, true, seg.wg_end);
                if (split > 1) s.q.dispatch(s.red[v], t.a, true, seg.y_q_cols, rows);
            } else if (fast) {
#else
            if (fast) {
#endif
                FastSet t(rows, 2);  // M is rows here
                t.add(w, xq[&s - r], nullptr, s.logits, w.rows);
                launch(s, t);
            } else if (rows > 1 && merged()) {  // the four-row kernel keeps more loads in flight
                Set t;
                t.add(gemv_part(0, x, {{w, s.logits, w.rows}}, 4), false);
                launch(s, true, t);
            } else {
                gemv(s, true, x, {{w, s.logits, w.rows}});
            }
            const vm::ArgmaxKA a{s.logits, s.top, s.result, w.rows, at};
            s.q.dispatch(s.k.argmax_part, a, true, vm::argmax_parts(w.rows), rows);
            s.q.dispatch(s.k.argmax_final, a, true, rows, 1, 1, 64);
            base += s.out.rows;
        }
        M = keep;
    }
    std::vector<int> read_argmax(uint32_t rows, float* margin) {
        std::vector<int> arg(rows, -1);
        for (uint32_t t = 0; t < rows; ++t) {
            float best = -INFINITY, second = -INFINITY;
            for (auto& s : r) {
                float v;
                std::memcpy(&v, &s.result[2 * t], 4);
                if (!(v < 3e38f)) die("non-finite logit");
                if (v > best) {
                    second = best;
                    best = v;
                    arg[t] = int(s.result[2 * t + 1]);
                } else if (v > second) {
                    second = v;
                }
            }
            if (margin) *margin = best - second;  // between the ranks' best tokens
        }
        return arg;
    }

    bool prefill_path(uint32_t rows) const { return fast_prefill && rows >= kPrefillMinM; }
    // Trunk forward of `rows` tokens at positions base.. . Keeps their final normed hidden in h_rows (needed by
    // the draft block) and returns the greedy next token of rows logits_from..rows-1. Does not move `pos`.
    // On the prefill path it also appends the rows to the draft block's attention cache.
    std::vector<int> forward(const int* toks, uint32_t rows, uint32_t base, uint32_t logits_from,
                             float* margin = nullptr) {
        if (!rows || rows > cap) die("forward: row count beyond the allocated buffers");
        if (base + rows > ctx_rows) die("context capacity exceeded");
        const bool dumping = !dump.empty(), fast = prefill_path(rows);
        M = rows;
        trunk = true;
        cur = (cur + 1) % (lanes > 4 ? 3 : 2);
        const uint32_t at = pos;
        pos = base;
        if (fast) {
            vm::EmbedBatchKA eb{};
            eb.dim = D;
            eb.M = M;
            for (uint32_t t = 0; t < M; ++t) {
                if (toks[t] < 0 || uint32_t(toks[t]) >= vm::kVocab) die("token id out of range");
                eb.toks[t] = uint32_t(toks[t]);
            }
            for (auto& s : r) {
                eb.q = s.embd.q; eb.d = s.embd.d; eb.s = s.S;
                s.q.dispatch(s.k.embed_batch, eb, true, D / 256u, M, 1u, 256u);
                open_reads_q8(s, true, nullptr, nullptr, 0);
            }
        } else for (auto& s : r) {
            for (uint32_t t = 0; t < M; ++t) {
                if (toks[t] < 0 || uint32_t(toks[t]) >= vm::kVocab) die("token id out of range");
                s.q.dispatch(s.k.embed, vm::EmbedKA{s.embd.q, s.embd.d, s.S + size_t(t) * 3 * D, uint32_t(toks[t]), D},
                             !t, D / 256);
            }
            open_reads(s, true, nullptr, nullptr, nullptr, 0);
        }
        if (dumping) {
            flush();
            std::vector<float> e, all = get(r[0].S, size_t(M) * 3 * D);
            for (uint32_t t = 0; t < M; ++t) e.insert(e.end(), all.begin() + size_t(t) * 3 * D, all.begin() + size_t(t) * 3 * D + D);
            tap("embed", e, M);
        }
        for (uint32_t i = 0; i < nblocks; ++i) {
            char tag[8];
            std::snprintf(tag, sizeof tag, "b%02u.", i);
            if (fast) {
                run_block_prefill(i, tag);
                continue;
            }
            run_block(int(i), tag);
            // Long forwards would overrun the AQL ring: submit per block.
            if (M > 4) flush();
        }
        if (fast) {  // the draft block's attention rows and the last row's logits ride in the same submission
            if (dumping || probe || !finals.empty()) {
                flush();
                h_rows = get(head_in(r[0]), size_t(M) * D);
                add_finals();
                if (dumping) tap("final", h_rows, M);
            }
            if (use_mtp) record_mtp_append_gpu(toks, rows, base);
            if (logits_from < rows) record_argmax(logits_from, rows - logits_from, false);
            flush();
            pos = at;
            trunk = false;
            return logits_from < rows ? read_argmax(rows - logits_from, margin) : std::vector<int>{};
        }
        // A fast verify step submits the logits with the blocks: one doorbell and one wait less.
        fast_steps += fast_m();
        const bool joint = fast_m() && !dumping && !probe && finals.empty() && logits_from < M;
        if (!joint) flush();
        if (dumping || probe || !finals.empty()) h_rows = get(head_in(r[0]), size_t(M) * D), add_finals();
        if (dumping) tap("final", h_rows, M);
        std::vector<int> out;
        if (logits_from < M) out = argmax(logits_from, M - logits_from, false, margin);
        pos = at;
        trunk = false;
        return out;
    }

    // Records one whole raw token at position `at` (arguments only; nothing runs). The token id is patched in later.
    void record_step(uint32_t at) {
        if (at >= ctx_rows) die("context capacity exceeded");
        const uint32_t keep = pos;
        M = 1;
        pos = at;
        for (uint32_t k = 0; k < R; ++k) {
            Rank& s = r[k];
            token_at[k] = &s.q.dispatch(s.k.embed, vm::EmbedKA{s.embd.q, s.embd.d, s.S, 0, D}, true, D / 256, 1, 1, 256,
                                        0, false, true)->token;
            open_reads(s, true, nullptr, nullptr, nullptr, 0);
        }
        for (uint32_t i = 0; i < nblocks; ++i) run_block(int(i), "");
        record_argmax(0, 1, false);
        pos = keep;
        recorded = true;
    }
    void drop_recorded() {
        if (!recorded) return;
        for (auto& s : r) s.q.discard();
        seq = seq_done;
        used = used_done;
        recorded = false;
        ++steps_dropped;
    }
    // ---- one step over several chats (--lanes): every row is the next token of a chat, or of one chat at following positions
    static vm::LaneRows lane_table(const std::vector<vm::LaneRow>& rows, uint32_t per_lane) {
        vm::LaneRows a{};
        a.lane_rows = per_lane;
        for (const vm::LaneRow& w : rows) {
            const uint32_t t = a.m++;
            a.row[t] = w.pos | w.lane << vm::kPositionBits;
            if (t && w.lane == rows[t - 1].lane) {
                if (w.pos != rows[t - 1].pos + 1) die("lanes: rows of one chat must follow each other");
                a.run[a.runs - 1] += 1u << 8;
            } else {
                for (uint32_t i = 0; i < t; ++i) if (rows[i].lane == w.lane) die("lanes: the rows of a chat must be consecutive");
                a.run[a.runs++] = t | 1u << 8;
            }
        }
        return a;
    }
    // Records the step (arguments only; nothing runs). One row takes the path of raw decode. Tokens are patched in later.
    void record_rows(const std::vector<vm::LaneRow>& rows) {
        if (rows.empty() || rows.size() > vm::kLaneMaxRows) die("lanes: rows out of range");
        for (const vm::LaneRow& w : rows) if (w.lane >= lanes || w.pos >= ctx_rows) die("lanes: context capacity exceeded");
        rec_rows = rows;
        if (use_mtp) cur = (cur + 1) % (lanes > 4 ? 3 : 2);  // never recorded ahead then; the drafts read the hidden rows of the last step
        if (rows.size() == 1) {
            set_lane(rows[0].lane);
            // Stock scalar GDP expects the exact state at p%8. First
            // materialize to a non-overlapping slot, then copy after a
            // dispatch barrier. Never alter live metadata while recording.
            if (replay_live[lane]) {
                const uint32_t p = rows[0].pos, origin = replay_origin[lane];
                if (p < origin) die("GDP replay before origin");
                for (auto& s : r) for (auto& b : s.blocks) if (b.mixer == 'G') {
                    vm::GdpReplayKA ka{};
                    ka.g = b.gdp;  // set_lane already offset both rings
                    ka.runs[0] = {0, 0, p, 0, origin};
                    s.q.dispatch(s.k.gdp_replay, ka, true, ka.g.nh, 4);
                    const uint32_t bytes = uint32_t(gdp_state(ka.g.nh));
                    const uint64_t src = ka.g.s_ring + ((origin + 6u) & 7u) * bytes;
                    const uint64_t dst = ka.g.s_ring + (p & 7u) * bytes;
                    if (src != dst) s.q.dispatch(s.k.state_copy, vm::StateCopyKA{dst, src, bytes, 0}, true,
                                                  (bytes + vm::kCacheCopyGroup - 1) / vm::kCacheCopyGroup);
                }
            }
            record_step(rows[0].pos);
            for (uint32_t k = 0; k < R; ++k) lane_token[k][0] = token_at[k];
            return;
        }
        set_lane(0);  // the lane kernels find a row's caches from those of lane 0
        lane_rows = lane_table(rows, ctx_rows);
        M = uint32_t(rows.size());
        trunk = lane_step = true;
        if (!fast_m()) die("lanes: needs merge, merge_m, cells, half, overlap and bf16 routers");
        for (uint32_t k = 0; k < R; ++k) {
            Rank& s = r[k];
            for (uint32_t t = 0; t < M; ++t)
                lane_token[k][t] = &s.q.dispatch(s.k.embed, vm::EmbedKA{s.embd.q, s.embd.d, s.S + size_t(t) * 3 * D, 0, D}, !t, D / 256, 1, 1, 256, 0, false, true)->token;
            open_reads(s, true, nullptr, nullptr, nullptr, 0);
        }
        for (uint32_t i = 0; i < nblocks; ++i) run_block(int(i), "");
        record_argmax(0, M, false);
        trunk = lane_step = false;
        recorded = true;
    }
    // Runs one step: toks[t] is the input token of rows[t]; returns the greedy next token of every row. `next`: the rows
    // expected in the following step; its packets are recorded while this one runs (empty: do not).
    std::vector<int> step_rows(const std::vector<vm::LaneRow>& rows, const std::vector<int>& toks, const std::vector<vm::LaneRow>& next) {
        if (toks.size() != rows.size()) die("lanes: one token per row");
        for (int t : toks) if (t < 0 || uint32_t(t) >= vm::kVocab) die("token id out of range");
        if (recorded && rec_rows != rows) drop_recorded();
        steps_ahead += recorded;
#ifdef M5N_TAGS
        if(abl==7)for(auto& s:r)s.q.tag=true;
#endif
        if (!recorded) record_rows(rows);
        for (uint32_t k = 0; k < R; ++k)
            for (size_t t = 0; t < rows.size(); ++t) *lane_token[k][t] = uint32_t(toks[t]);
        for (auto& s : r) s.q.submit();
        recorded = false;
        seq_done = seq;
        used_done = used;
        ++lane_steps[rows.size()];
        // Record-ahead may be discarded, so update the epoch only on submission.
        if (replay) for (const auto& w : rows) {
            if (!replay_live[w.lane]) replay_origin[w.lane] = w.pos;
            replay_live[w.lane] = rows.size() > 1;
        }
        if (ahead && !use_mtp && !next.empty()) record_rows(next);
        join();
#ifdef M5N_TAGS
        if(abl==7)for(auto& s:r)s.q.read_tags();
        if(abl==11 && cap_rows){
            std::ofstream out("real"+std::to_string(cap_rows)+".bin",std::ios::binary);
            uint32_t hdr[]={cap_rows,snap.rows,snap.cols,unsigned(snap.xd!=nullptr)};
            out.write((char*)hdr,sizeof hdr);
            auto dump=[&](const void* src,size_t n){
                std::vector<char> v(n);sys.from_device(v.data(),src,n);out.write(v.data(),n);
            };
            dump(saved,cap_rows*3072*9/8);
            size_t n=size_t(snap.rows)*snap.cols;
            dump(snap.wq,n);dump(snap.wd,n/16);
            if(!out)die("snapshot write");
            cap_rows=0;
        }
#endif
        return read_argmax(uint32_t(rows.size()), nullptr);
    }
    // Raw step without host work between tokens: the next token's packets are recorded while this one runs.
    vm::HeatGuard heat;
    void stay_cool() {  // between steps only: nothing is running on the cards here
        stop_if_asked();
        for (int i = 0; !heat.wait(std::chrono::milliseconds(100)); stop_if_asked())
            if (++i == 1200) die("the cards stay too hot, or their temperature cannot be read");
    }
    int step(int token, float* margin) {
        stay_cool();
        if (use_mtp || !dump.empty()) {
            const int next = forward(&token, 1, pos, 0, margin)[0];
            if (use_mtp) keep_rows(1);
            ++pos;
            return next;
        }
        if (token < 0 || uint32_t(token) >= vm::kVocab) die("token id out of range");
        if (!recorded) record_step(pos);
        for (auto* t : token_at) *t = uint32_t(token);
        for (auto& s : r) s.q.submit();
        recorded = false;
        seq_done = seq;
        used_done = used;
        ++pos;
        if (ahead && pos < ctx_rows) record_step(pos);
        join();
        return read_argmax(1, margin)[0];
    }

    // Chunked prefill from position 0; returns the first generated token. Leaves pos = prompt length.
    // Exchange flags hold the last sequence number written and are compared as signed differences. A flag of a rarely
    // used row must never fall half the number space behind, so start over long before that (no launch is in flight here).
    static constexpr uint32_t kSeqRenew = 1u << 30;
    void renew_sequences() {
        if (seq < kSeqRenew && seq_p < kSeqRenew) return;
        flush();
        const std::vector<uint8_t> z(std::max(size_t(vm::kArRanks) * vm::kArChunks * 64,
                                              size_t(vm::kPArBanks) * vm::kPArRanks * vm::kPArMaxTiles * 64u), 0);
        for (auto& s : r) {
            if (s.flags) sys.to_device(s.flags, z.data(), size_t(vm::kArRanks) * vm::kArChunks * 64);
            if (s.ar_flags) sys.to_device(s.ar_flags, z.data(), size_t(vm::kPArBanks) * vm::kPArRanks * vm::kPArMaxTiles * 64u);
        }
        std::fprintf(stderr, "vj_m5n_engine: exchange sequence numbers restarted\n");
        seq = seq_done = seq_p = 0;
    }
    std::array<vm::ResidentPrefix, vm::kLaneMaxLanes> resident;
#include "tools/m5n/m5n_retained.inc"
#ifdef M5N_V4
    // Keep the stock Q8 view as the parity reference and for scalar prefill.
    // The multi-row candidate reads four-bit values for the common prefix.
    void pack_archive() {
        size_t plane=0;
        for(auto& s:r){
            const auto pack=[&](Block& b) {
                if(b.v4) return;
                const auto& src=snapshot.root.planes.at(plane);
                plane+=2;
                std::vector<uint8_t> v(size_t(boundary)*136);
                size_t n=0;
                for(auto& pg:src.pages) for(size_t i=0;i<pg->size();i+=mk::kKvRow){
                    const auto* row=pg->data()+i;
                    auto* out=v.data()+136*n++;
                    for(int j=0;j<128;++j) {
                        auto nibble=[](int x){return 8+((x*7+(x<0?-63:63))/127);};
                        out[j]=uint8_t(nibble(int8_t(row[256+j*2])) | (nibble(int8_t(row[257+j*2]))<<4));
                    }
                    float sc[2];
                    std::memcpy(sc,row+520,8);
                    for(auto& z:sc) z*=127.f/7.f;
                    std::memcpy(out+128,sc,8);
                }
                if(n!=boundary)die("bad V4 root length");
                b.v4=static_cast<uint8_t*>(s.q.alloc(v.size()));
                sys.to_device(b.v4,v.data(),v.size());
            };
            for(auto& b:s.blocks)if(b.mixer!='G')pack(b);
            pack(s.mtp);
            ++plane;
        }
    }
#endif
    int prefill(const std::vector<int>& ids, uint32_t chunk, float* margin, uint32_t* offset=nullptr) {
#ifdef M5N_RADIX
        if(index_mode==stride2) for(auto& rank:r) for(auto& block:rank.blocks) block.prior_rows.m=0;
#endif
        replay_live[lane] = false;  // prefill starts fresh or restores a stock prompt snapshot
        drop_recorded();
        renew_sequences();
        pos = 0;  // ring buffers and KV caches need no clearing: position 0 never reads them
        for (auto& s : r) s.prev = s.hzero;
        cached = 0;
        vm::PromptCache::Plan plan;
        const bool keep = cache_use && cache_pages && chunk == vm::kCacheChunk && fast_prefill && dump.empty() && !probe && finals.empty();
        const bool local = kResident && cache_use && cache_slots && chunk == vm::kCacheChunk;
        const uint32_t checkpoint = local ? uint32_t((ids.size() - 1) / chunk * chunk) : 0;
        if(offset && *offset){
            pos=*offset;
            if(use_mtp) for(uint32_t k=0;k<R;++k)r[k].prev=lane_prev[lane][k];
        } else if (kResident) {
            if (local) exchange_resting(ids);
            if (local) pos = cached = resident[lane].match(ids);
#ifdef M5N_COW
#ifdef M5N_V4
            if (archive_loaded && !r[0].mtp.v4) pack_archive();
#endif
            if (archive_locked && cached<boundary) die("refusing nonmatching shared prefix");
#endif
            if (cached) {
                record_state(lane, false);
                for (auto& s : r) s.prev = s.cache_prev;
            }
            resident[lane].tokens.clear();
        }
        if (keep) {
            if (ids.size() > ctx_rows) die("context capacity exceeded");
            plan = pcache.begin(ids, use_mtp);
            if (plan.resume) {  // these copies go out with the first chunk
                record_pages(plan.load, false);
                record_state(uint32_t(plan.slot), false);
                for (auto& s : r) s.prev = s.cache_prev;
                pos = cached = plan.resume * vm::kCacheChunk;
            }
        }
        size_t saved = 0;
        const auto store = [&] {  // the table of the pages that were loaded is free again: every forward ends with a wait
            if (plan.store.empty() && plan.saves.empty()) return;
            record_pages(plan.store, true);
            flush();
        };
        int next = -1;
        const size_t end=offset?std::min(ids.size(),size_t(pos)+chunk):ids.size();
        for (const auto& c : vm::prefill_plan(end, chunk, pos)) {
            const uint32_t rows = uint32_t(c.rows), base = uint32_t(c.begin);
            if (stop_prompt && stop_prompt()) {
                if (keep) {
                    const uint32_t done = base / vm::kCacheChunk;
                    const int slot = done > plan.resume ? pcache.extra(plan, done) : -1;
                    if (slot >= 0) record_state(uint32_t(slot), true);
                    pcache.cut(plan, done);
                    if (pos > cached) store();
                    else flush();
                }
                return -1;
            }
            stay_cool();
            const bool final=base+rows==ids.size();
            const auto out = forward(ids.data() + base, rows, base, final ? rows - 1 : rows, margin);
            if (use_mtp) {
                if (!prefill_path(rows)) {  // else done by forward
                    mtp_append(ids.data() + base, 0, rows, base);
                    if (rows > 4) flush();
                }
                keep_rows(rows);
            }
            pos = base + rows;
            if (kResident && pos % 8192 == 0) std::fprintf(stderr, "lane %u prefill %u/%zu at %lld ms\n", lane, pos, ids.size(), (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
            if (local && pos == checkpoint) record_state(lane, true);
            if (saved < plan.saves.size() && pos == plan.saves[saved].chunks * vm::kCacheChunk) record_state(plan.saves[saved++].slot, true);  // before the next chunk
            if (final) next = out.back();
            else if(offset){*offset=pos;return -1;}
        }
        if (saved != plan.saves.size()) die("prompt cache: a checkpoint was missed");
        store();
        if (local) { resident[lane].save(ids, checkpoint); publish(); }
        return next;
    }

#include "tools/m5n/m5n_cache_engine.inc"
#include "tools/m5n/m5n_spec_engine.inc"

    void save() {
        if (dump.empty()) return;
        if (mkdir(dump.c_str(), 0755)) die("dump: cannot create the new directory " + dump + " (it must not exist yet)");
        for (const auto& [name, t] : taps) {
            std::ofstream f(dump + "/" + name + ".npy", std::ios::binary);
            std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                            std::to_string(t.second.size() / t.first) + ", " + std::to_string(t.first) + "), }";
            while ((10 + h.size() + 1) % 64) h += ' ';
            h += '\n';
            const uint16_t n = uint16_t(h.size());
            f.write("\x93NUMPY\x01\x00", 8);
            f.write(reinterpret_cast<const char*>(&n), 2);
            f.write(h.data(), h.size());
            f.write(reinterpret_cast<const char*>(t.second.data()), t.second.size() * 4);
            if (!f) die("cannot write " + dump);
        }
    }
};

// Speculative backend (contract: core/m5n_spec.hpp). `truth` (--draft-test) replaces the drafts by known raw
// tokens with a corrupted one now and then, so accept, partial accept and rollback are all exercised.
struct SpecBackend {
    Engine& e;
    const std::vector<int>* truth = nullptr;
    size_t done = 0, drafts = 0;  // committed generated tokens; draft counter
    std::array<int, vm::kMtpDepth + 1> rows{};
    bool drafted = false;
    double draft_ms = 0, verify_ms[vm::kMtpDepth + 2] = {};  // verify by rows
    uint32_t drafts_run = 0, verifies[vm::kMtpDepth + 2] = {};
    using Clock = std::chrono::steady_clock;
    static double since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

    int32_t mtp_draft_one(int32_t token, int i, float& margin) {
        e.stay_cool();
        const auto t0 = Clock::now();
        e.mtp_run(&token, 1, e.pos + uint32_t(i), [i](Rank& s) { return std::array<const float*, 2>{i ? s.h : s.prev, nullptr}; });
        token = e.argmax(0, 1, true, &margin)[0];
        draft_ms += since(t0), ++drafts_run;
        if (truth) {
            const size_t at = done + 1 + size_t(i);
            token = at < truth->size() ? (*truth)[at] : 1;
            if (++drafts % 5 == 0) token = token == 1 ? 2 : 1;
            margin = drafts % 3 ? 7.0f : 0.1f;  // drives the gate through every depth and the draft-but-drop path
        }
        drafted = true;
        return token;
    }
    void mtp_draft(int32_t pending, int k, int32_t* out) {
        float margin;
        for (int i = 0; i < k; ++i) pending = out[i] = mtp_draft_one(pending, i, margin);
    }
    void verify(std::span<const int32_t> in, int32_t* pred) {
        for (size_t t = 0; t < in.size(); ++t) rows[t] = in[t];
        e.stay_cool();
        const auto t0 = Clock::now();
        const auto out = e.forward(rows.data(), uint32_t(in.size()), e.pos, 0);
        verify_ms[in.size()] += since(t0), ++verifies[in.size()];
        std::copy(out.begin(), out.end(), pred);
    }
    void rollback(int keep) {
        // GDP rings and attention caches are position-indexed: rollback is just the new position. The draft
        // already wrote the MTP rows of the first fed token from its true previous hidden.
        const uint32_t first = drafted ? 1u : 0u, n = uint32_t(keep) - first;
        e.mtp_append(rows.data() + first, first, n, e.pos + first);
        e.keep_rows(uint32_t(keep));
        e.pos += uint32_t(keep);
        done += size_t(keep);
        drafted = false;
    }
};

// Hottest HBM of the amdgpu cards in C, 0 when it cannot be read.
double hbm_c() {
    double hot = 0;
    for (int i = 0; i < 64; ++i) {
        const std::string d = "/sys/class/hwmon/hwmon" + std::to_string(i) + "/";
        std::string name, label;
        std::ifstream(d + "name") >> name;
        std::ifstream(d + "temp3_label") >> label;
        double t = 0;
        if (name == "amdgpu" && label == "mem" && std::ifstream(d + "temp3_input") >> t) hot = std::max(hot, t / 1000);
    }
    return hot;
}
// Between requests, outside every timing: the site guard stops all GPU work at 75 C HBM.
bool no_cool_down = false;  // --serve: nobody waits a minute for an answer; the heat guard still pauses between steps
void cool_down(double start = 64, double until = 57) {
    if (no_cool_down || hbm_c() < start) return;
    const auto t0 = std::chrono::steady_clock::now();
    while (hbm_c() > until && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(60)) {
        stop_if_asked();
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}

std::vector<int> int_list(const std::string& s) {
    std::vector<int> v;
    std::stringstream in(s);
    std::string part;
    while (std::getline(in, part, ',')) v.push_back(std::stoi(part));
    return v;
}

}  // namespace

void print_profile(const Engine& e, std::FILE* to) {
        for (uint32_t k = 0; k < R; ++k)
            for (const auto& [name, t] : e.r[k].q.times)
                std::fprintf(to, "profile rank %u %-30s %7llu launches %10.1f us total %8.2f us each\n", k, name.c_str(),
                             (unsigned long long)t.first, t.second, t.second / double(t.first));
        for (uint32_t k = 0; k < R; ++k) {
            const auto& q = e.r[k].q;
            std::fprintf(to, "path rank %u: span %.1f us, idle between stages %.1f us (%u stages, %.2f us each)\n", k,
                         q.span_us, q.idle_us, q.stages, q.idle_us / q.stages);
            for (const auto& [name, t] : q.path)
                std::fprintf(to, "path rank %u %-30s %7u stages %10.1f us %8.2f us each %5.1f%%\n", k, name.c_str(), t.first,
                             t.second, t.second / t.first, 100 * t.second / q.span_us);
        }
}

#include "tools/m5n/m5n_wide_sched.hpp"
#include "tools/m5n/m5n_request.hpp"
#include "tools/m5n/m5n_serve.hpp"

// A request line, see main.
struct Req { std::string id; std::vector<int> ids; int max_new; std::string tune, merge, overlap, prequant, half, attn_down, burst4, merge_m, cells, chunk, spec, k, gate, profile, dump, draft_test, finals, fast_m, draft_screen, step_opts, cache; };

// The next good request of --serve into `out`; a bad line is answered and skipped. False: none yet (block = false), or the end.
bool read_serve(vm::LineSource& in, bool block, size_t room, Req& out) {
    std::string line;
    const auto idle = [] {
        stop_if_asked();
        if (std::ferror(stdout)) die("nobody reads the answers");
    };
    idle();
    for (int k = 0; (block || k < 8) && in.next(line, block, idle); ++k) {  // bad lines must not hold up running chats
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        vm::ServeRequest q;
        std::string bad = vm::parse_serve(line, int(vm::kVocab), room, q);
        if(bad.empty() && !q.base.empty()){
            if(q.base!=in.wire_id || in.wire_prefix.empty() ||
               in.wire_prefix.size()+q.ids.size()+q.max_new>room)bad="invalid prefix reference";
            else q.ids.insert(q.ids.begin(),in.wire_prefix.begin(),in.wire_prefix.end());
        } else if(bad.empty() && q.ids.size()>8192){
            const auto count=(q.ids.size()-1)/1024*1024;
            in.wire_prefix.assign(q.ids.begin(),q.ids.begin()+count);
            in.wire_id=q.id;
        }
        if (bad.empty()) {
            out = Req{};
            out.id = q.id, out.ids = std::move(q.ids), out.max_new = q.max_new, out.cache = q.cache ? "" : "0";
            return true;
        }
        std::string text;  // it may repeat a key of the line: keep the answer valid JSON
        for (char c : bad) text += c == '"' || c == '\\' || uint8_t(c) < 0x20 ? '?' : c;
        std::printf("VJ_M5N_ERROR {\"id\":%s,\"error\":\"%s\"}\n", q.id.c_str(), text.c_str());
        std::fflush(stdout);
        idle();
    }
    return false;
}

// --lanes: all requests over `lanes` chats at once, raw greedy decode. One result line per request in the order they end, then
// one summary line. max_k > 0 (--spec mtp): with drafts of the MTP block, up to max_k per chat and step. test: the drafts are
// replaced by known raw tokens, some corrupted. check: every first draft is also made alone and must be the same. A request's decode_ms holds only the steps it took part in, not the prompts of others between them.
void serve_lanes(Engine& e, std::deque<Req>& reqs, int lanes, const std::vector<int>& eos, int chunk, int max_k, bool test, bool check, std::FILE* out = stdout, vm::LineSource* in = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    struct Backend {
        Engine& e;
        std::deque<Req>& reqs;
        int chunk;
        decltype(since)& ms_since;
        bool check = false;
        std::vector<std::vector<int>> truth{};            // raw ids by request (--draft-test)
        std::array<size_t, vm::kLaneMaxLanes> serving{};  // the request of each lane
        uint64_t faked = 0, checked = 0, differ = 0;
        std::vector<vm::LaneRequest> todo{};
        vm::LineSource* in = nullptr;  // --serve
        bool cache = false;            // off for the warm-up and the reference runs
        std::vector<uint32_t> cached{};  // by request
        std::deque<std::vector<int>> ended{};  // --serve: finished chats, to be stored with their answers when nothing else is to do
        // --serve: adds the requests that have arrived. idle: no chat is running, so wait for one, and use the time.
        void more(bool idle) {
            if (!in) return;
            Req q;
            if (idle && cache) {
                e.stop_prompt = [this] { return in->pending(); };
                for (; !ended.empty() && !in->pending(); ended.pop_front()) {
                    e.cache_use = true;
                    e.prefill_lane(0, ended.front(), vm::kCacheChunk);
                }
                e.stop_prompt = nullptr;
            }
            const size_t had = reqs.size();
            // A few at a time, so that running chats go on; more than 64 waiting ones stay in the pipe.
            while (reqs.size() < had + vm::kLaneMaxLanes && reqs.size() < cached.size() + 64 && read_serve(*in, idle && reqs.size() == had, e.ctx_rows, q)) {
#ifdef M5N_COW
                if(q.ids.size()<=e.ctx_rows-Engine::boundary && e.archive_loaded) {
                    const auto& base=e.snapshot.root.prefix.tokens;
                    if(base.size()!=Engine::boundary || q.ids.size()+q.max_new>e.ctx_rows-base.size())die("invalid shared archive tail");
                    q.ids.insert(q.ids.begin(),base.begin(),base.end());
                }
#endif
                reqs.push_back(std::move(q));
                todo.push_back({&reqs.back().ids, reqs.back().max_new});
            }
        }
        bool open() const { return in && !in->ended(); }
        double owed = 0;  // host time of the last commit, counted with the next draft or step
        uint64_t affinity(uint32_t lane, size_t i) const {
            return kResident && cache && reqs[i].cache != "0" ? e.affinity(lane, reqs[i].ids) : 0;
        }
        bool interleave()const{return kResident && in && cache && !e.cache_pages && e.snapshot.path.empty();}
        int prefill_slice(uint32_t lane,size_t i,uint32_t& offset,double& ms){
            return prefill(lane,i,ms,&offset);
        }
        int prefill(uint32_t lane, size_t i, double& ms,uint32_t* offset=nullptr) {
            const bool start=!offset||!*offset;
            cool_down();
            e.drop_recorded();
            const double paused = e.heat.paused_ms();
            const auto t = Clock::now();
            serving[lane] = i;
            e.cache_use = cache && reqs[i].cache != "0";
            const int first = e.prefill_lane(lane, reqs[i].ids, uint32_t(reqs[i].chunk.empty() ? chunk : std::stoi(reqs[i].chunk)),offset);
            ms = ms_since(t) - (e.heat.paused_ms() - paused);  // the heat guard waits before every chunk
            cached.resize(std::max(cached.size(), i + 1));
            if(start)cached[i] = e.cached;
            if(offset && first<0 && *offset==32 && reqs[i].ids.size()>8192)
                fprintf(stderr,"stream prefill start lane %u rows %zu\n",lane,reqs[i].ids.size());
            return first;
        }
        std::vector<int> step(const std::vector<vm::LaneRow>& rows, const std::vector<int>& toks, const std::vector<vm::LaneRow>& next, double& ms) {
            e.stay_cool();  // outside the step time
            const auto t = Clock::now();
            auto out = e.step_rows(rows, toks, next);
            ms = ms_since(t) + owed;
            owed = 0;
            return out;
        }
        std::vector<vm::LaneDraft> draft(int depth, const std::vector<vm::LaneRow>& rows, const std::vector<int>& toks, const std::vector<uint32_t>& from, double& ms) {
            std::vector<Engine::HiddenRow> before;
            for (size_t t = 0; t < rows.size(); ++t) before.push_back(depth ? e.draft_hidden(from[t]) : e.lane_prev[rows[t].lane]);
            e.stay_cool();
            std::vector<Engine::Draft> alone;
            if (check && !depth && rows.size() > 1)
                for (size_t t = 0; t < rows.size(); ++t) e.stay_cool(), alone.push_back(e.draft_lanes({rows[t]}, {toks[t]}, {before[t]})[0]);
            e.stay_cool();
            const auto t0 = Clock::now();
            const auto got = e.draft_lanes(rows, toks, before);
            ms = ms_since(t0) + owed;
            owed = 0;
            for (size_t t = 0; t < alone.size(); ++t) ++checked, differ += alone[t].token != got[t].token || alone[t].margin != got[t].margin;
            std::vector<vm::LaneDraft> out;
            for (size_t t = 0; t < rows.size(); ++t) {
                out.push_back({got[t].token, got[t].margin});
                if (truth.empty()) continue;
                const Req& q = reqs[serving[rows[t].lane]];
                const auto& want = truth[serving[rows[t].lane]];
                const size_t at = rows[t].pos - q.ids.size() + 1;
                int& d = out.back().token;
                d = at < want.size() ? want[at] : 1;
                if (++faked % 5 == 0) d = d == 1 ? 2 : 1;
                out.back().margin = faked % 3 ? 7.0f : 0.1f;  // drives the gate through every depth and the draft-but-drop path
            }
            return out;
        }
        void commit(const std::vector<vm::LaneCommit>& done) {
            const auto t0 = Clock::now();
            std::vector<vm::LaneRow> rows;
            std::vector<int> toks;
            std::vector<Engine::HiddenRow> before;
            for (const auto& c : done) {  // a draft launch has written the first row of a chat already, from the same hidden row
                for (uint32_t i = c.drafted; i < c.keep; ++i)
                    rows.push_back({c.lane, c.pos + i}), toks.push_back(c.fed[i]), before.push_back(i ? e.hidden(c.first + i - 1) : e.lane_prev[c.lane]);
                e.lane_prev[c.lane] = e.hidden(c.first + c.keep - 1);
            }
            e.append_lanes(rows, toks, before);
            owed = ms_since(t0);
        }
    } be{e, reqs, chunk, since, check};
    std::vector<vm::LaneRequest>& todo = be.todo;
    for (const Req& q : reqs) todo.push_back({&q.ids, q.max_new});
    const bool profile = e.r[0].q.profile;
    for (auto& s : e.r) s.q.set_profile(false);
    double ms;
    if (!reqs.empty() && !kResident) be.prefill(0, 0, ms);  // first-launch costs stay out of the timings
    for (auto& s : e.r) s.q.set_profile(profile);
    const auto hist = [](const auto& v, auto show) {
        std::string s = "[";
        for (size_t i = 1; i < v.size(); ++i) s += (i > 1 ? "," : "") + show(v[i]);
        return s + "]";
    };
    const auto count = [](uint64_t n) { return std::to_string(n); };
    if (max_k && test) {
        std::vector<std::vector<int>> raw(reqs.size());
        vm::run_lanes(be, todo, 1, {}, e.topk, [&](size_t i, const vm::LaneResult& q) { raw[i] = q.ids; });
        be.truth = raw;
    }
    be.cache = true, be.in = in;
    const auto steps0 = e.lane_steps;
    const double paused0 = e.heat.paused_ms();
    const uint64_t ahead0 = e.steps_ahead, dropped0 = e.steps_dropped;
    const auto list = [](const auto& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
        return s + "]";
    };
    const auto result = [&](size_t i, const vm::LaneResult& q) {
        if (e.retain) e.touch_resting(q.lane);
        std::string ids;
        for (size_t t = 0; t < q.ids.size(); ++t) ids += (t ? "," : "") + std::to_string(q.ids[t]);
        std::fprintf(out, "VJ_M5N_RESULT {\"id\":%s,\"prompt_tokens\":%zu,\"chunk\":%d,\"spec\":\"%s\",\"prefill_ms\":%.3f,\"ids\":[%s],"
                    "\"decode_ms\":%.3f,\"drafted\":%u,\"accepted\":%u,\"k_hist\":%s,\"tried\":%s,\"hit\":%s,"
                    "\"fast_m\":%d,\"fast_steps\":0,\"draft_screen\":%d,\"lanes\":%d,\"lane\":%u,\"ended\":\"%s\",\"steps_by_rows\":%s,\"cached_tokens\":%u}\n",
                    reqs[i].id.c_str(), reqs[i].ids.size(), reqs[i].chunk.empty() ? chunk : std::stoi(reqs[i].chunk), max_k ? "mtp" : "off", q.prefill_ms, ids.c_str(),
                    q.decode_ms, q.drafted, q.accepted, list(q.k_hist).c_str(), list(q.tried).c_str(), list(q.hit).c_str(), int(e.fast_opt), int(max_k > 0), lanes, q.lane, q.eos ? "eos" : "length", hist(q.steps, count).c_str(), be.cached[i]);
        std::fflush(out);
        if (!kResident && in && reqs[i].cache != "0") {
            be.ended.push_back(reqs[i].ids);
            be.ended.back().insert(be.ended.back().end(), q.ids.begin(), q.ids.end());
            if (be.ended.size() > size_t(lanes)) be.ended.pop_front();
        }
        if (in) std::vector<int>().swap(reqs[i].ids);  // a server must not grow with every request
    };
    vm::LaneGate gate;
    vm::WideStats ws;
    const vm::LaneStats st = max_k && e.wide_verify ? vm::run_lanes_wide(be,todo,uint32_t(lanes),eos,e.topk,max_k,gate,result,&ws)
                                   : max_k ? vm::run_lanes_spec(be, todo, uint32_t(lanes), eos, e.topk, max_k, gate, result)
                                   : vm::run_lanes(be, todo, uint32_t(lanes), eos, e.topk, result);
    std::fprintf(stderr,"thermal pause_ms=%.1f peak_j=%.1f\n",e.heat.paused_ms()-paused0,e.heat.peak_junction());
    if (ws.rounds) std::fprintf(stderr,"wide rounds=%zu split=%zu peak=%zu backoff=%zu\n",ws.rounds,ws.split,ws.max_rows,ws.backoffs);
    std::array<uint64_t, vm::kLaneMaxRows + 1> ran{};  // counted where the packets are submitted, not by the scheduler
    for (size_t i = 0; i < ran.size(); ++i) ran[i] = e.lane_steps[i] - steps0[i];
    const auto mean = [](const std::vector<float>& v) {
        double t = 0;
        for (float x : v) t += x;
        char b[32];
        std::snprintf(b, sizeof b, "%.3f", v.empty() ? 0.0 : t / double(v.size()));
        return std::string(b);
    };
    const auto median = [](std::vector<float> v) {
        char b[32];
        std::sort(v.begin(), v.end());
        std::snprintf(b, sizeof b, "%.3f", v.empty() ? 0.0 : double(v[v.size() / 2]));
        return std::string(b);
    };
    uint64_t ran_steps = 0;  // tok_s_per_lane: tok/s over the mean number of active lanes
    for (uint64_t v : ran) ran_steps += v;
    const double sec = std::max(st.decode_ms, 1e-9) / 1000;
    const auto text = [](const char* form, auto... v) {
        std::string t(size_t(std::snprintf(nullptr, 0, form, v...)) + 1, 0);
        std::snprintf(t.data(), t.size(), form, v...);
        t.pop_back();
        return t;
    };
    const std::string line = text("VJ_M5N_LANES {\"lanes\":%d,\"requests\":%zu,\"tokens\":%llu,\"decode_ms\":%.3f,\"prefill_ms\":%.3f,\"tok_s\":%.1f,"
                "\"tok_s_per_lane\":%.1f,\"steps_by_rows\":%s,\"mean_ms_by_rows\":%s,\"median_ms_by_rows\":%s,\"moved_steps\":%llu,"
                "\"sparse_mixed_steps\":%llu,\"steps_ahead\":%llu,\"steps_dropped\":%llu,"
                "\"heat_pause_ms\":%.0f,\"peak_junction_c\":%.0f,\"spec\":\"%s\",\"draft_ms\":%.3f,\"draft_runs\":%llu,\"drafts\":%llu,\"drafted\":%llu,"
                "\"accepted\":%llu,\"row_ms\":%.3f,\"draft_checked\":%llu,\"draft_differ\":%llu,\"draft_check\":%d,\"draft_test\":%d}\n",
                lanes, reqs.size(), (unsigned long long)st.tokens, st.decode_ms, st.prefill_ms, double(st.tokens) / sec, st.lane_steps ? double(st.tokens) / sec * double(ran_steps) / double(st.lane_steps) : 0.0,
                hist(ran, count).c_str(), hist(st.ms, mean).c_str(), hist(st.ms, median).c_str(), (unsigned long long)st.moved,
                (unsigned long long)st.sparse_mixed, (unsigned long long)(e.steps_ahead - ahead0), (unsigned long long)(e.steps_dropped - dropped0), e.heat.paused_ms() - paused0, e.heat.peak_junction(),
                max_k ? "mtp" : "off", st.draft_ms, (unsigned long long)st.draft_runs, (unsigned long long)st.drafts, (unsigned long long)st.drafted,
                (unsigned long long)st.accepted, max_k ? gate.row_ms() : 0.0, (unsigned long long)be.checked, (unsigned long long)be.differ, int(check), int(test));
    for (std::FILE* f : {out, stdout}) {
        std::fputs(line.c_str(), f);
        std::fflush(f);
        if (out == stdout) break;
    }
    if (profile) print_profile(e, out == stdout ? stderr : out);
}

// NAME=step-opts;spec;max-k;flags, see --variants. Empty: the default; off; 1; none.
struct Variant { std::string name, text; Engine::StepOpts opt; int max_k = 0; bool ahead = true, profile = false; };
std::vector<std::string> split_text(const std::string& s, char by) {
    std::vector<std::string> out(1);
    for (char c : s) c == by ? void(out.emplace_back()) : out.back().push_back(c);
    return out;
}
// --step-opts: empty for the default (all of them; the ones for 5 to 8 rows only with --lanes), "none" for the launches before these switches.
Engine::StepOpts parse_step_opts(const std::string& s, bool lanes) {
    Engine::StepOpts o;
    if (s.empty()) o.up_wide = o.router_quick = o.router_quick1 = o.up_wide1 = o.pre_gemm = o.pre_router_gemm = true, o.up_wide8 = o.router_split = lanes;
    else if (s != "none")
        for (const std::string& w : split_text(s, ',')) {
            if (w == "up-wide") o.up_wide = true;
            else if (w == "router-quick") o.router_quick = true;
            else if (w == "up-wide8") o.up_wide8 = true;
            else if (w == "router-split") o.router_split = true;
            else if (w == "router-quick1") o.router_quick1 = true;
            else if (w == "up-wide1") o.up_wide1 = true;
            else if (w == "pre-gemm") o.pre_gemm = true;
            else if (w == "pre-router-gemm") o.pre_router_gemm = true;
            else die("--step-opts: unknown " + w);
        }
    return o;
}
std::vector<Variant> parse_variants(const std::string& s) {
    std::vector<Variant> out;
    for (const std::string& one : split_text(s, '|')) {
        Variant v;
        const size_t eq = one.find('=');
        v.name = one.substr(0, eq), v.text = eq == std::string::npos ? "" : one.substr(eq + 1);
        if (v.name.empty() || v.name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos) die("--variants: bad name in " + one);
        for (const Variant& w : out) if (w.name == v.name || w.name + "_again" == v.name) die("--variants: " + v.name + " twice");
        auto f = split_text(v.text, ';');
        if (f.size() > 4) die("--variants: more than four fields in " + one);
        f.resize(4);
        v.opt = parse_step_opts(f[0], true);
        if (!f[1].empty() && f[1] != "off" && f[1] != "mtp") die("--variants: spec off|mtp in " + one);
        if (f[1] == "mtp") {
            v.max_k = f[2].empty() ? 1 : std::stoi(f[2]);
            if (v.max_k < 1 || v.max_k > int(vm::kMtpDepth)) die("--variants: max-k in " + one);
        } else if (!f[2].empty()) die("--variants: max-k without spec mtp in " + one);
        if (!f[3].empty())
            for (const std::string& w : split_text(f[3], ',')) {
                if (w == "no-ahead") v.ahead = false;
                else if (w == "profile") v.profile = true, v.ahead = false;
                else die("--variants: unknown flag " + w);
            }
        out.push_back(v);
    }
    if (out.size() > 1) {  // the first one again: the drift over the run
        out.push_back(out[0]);
        out.back().name += "_again";
    }
    return out;
}

int main(int argc, char** argv) {
    bool profile = false;
    std::string draft_map_file, snapshot_path; bool create_snapshot=false, wide_verify=false;
    bool retain = false, share_prefix = false;
    std::string gguf, overlay, kdir, ids, prompts, dump, devices = "0,0,0";
    if (const char* path = std::getenv("VJ_NANO_R5D_OVERLAY")) overlay = path;
    int n = 8, layers = vm::kBlocks, topk = mk::kAttnTopk;
    int lanes = 1, cache_mb = -1;  // -1: the default, 6144 with --serve, else none
    bool serve = false, cache_check = false;
    std::string eos_ids;
    int chunk = int(kMaxChunk), shortlist = 32768, min_k = 1, max_k = -1;  // max_k -1: the default, see below
    std::string spec = "off", tune, step_opts, variants, variant_dir = ".";
    bool legacy_kernels = false, draft_test = false, draft_check = false, mtp_probe = false, host_kernarg = false, ar_system = false, fence_all = false, no_merge = false, no_overlap = false, no_ahead = false, legacy_prefill = false, fast_m = false, draft_screen = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value for " + a);
            return argv[++i];
        };
        if (a == "--gguf" || a == "--pack") gguf = val();
        else if (a == "--experimental-nano-rslora") overlay = val();
        else if (a == "--kernels") kdir = val();
        else if (a == "--ids") ids = val();
        else if (a == "--prompts") prompts = val();
        else if (a == "-n") n = std::stoi(val());
        else if (a == "--dump") dump = val();
        else if (a == "--profile") profile = true;
        else if (a == "--devices") devices = val();
        else if (a == "--layers") layers = std::stoi(val());
        else if (a == "--dsa-topk") topk = std::stoi(val());  // test override (<= 2048)
        else if (a == "--spec") spec = val();
        else if (a == "--chunk") chunk = std::stoi(val());
        else if (a == "--draft-map") draft_map_file = val();
        else if (a == "--snapshot") snapshot_path=val();
        else if (a == "--save-prefix") create_snapshot=true;
        else if (a == "--wide-verify") wide_verify=true;
        else if (a == "--share-prefix") share_prefix = true;
        else if (a == "--retain-two") retain = true;
        else if (a == "--shortlist") shortlist = std::stoi(val());
        else if (a == "--min-k") min_k = std::stoi(val());
        else if (a == "--max-k") max_k = std::stoi(val());
        else if (a == "--host-kernarg") host_kernarg = true;
        else if (a == "--ar-system") ar_system = true;
        else if (a == "--fence-all") fence_all = true;
        else if (a == "--no-merge") no_merge = true;
        else if (a == "--no-overlap") no_overlap = true;
        else if (a == "--tune") tune = val();
        else if (a == "--step-opts") step_opts = val();
        else if (a == "--variants") variants = val();
        else if (a == "--variant-dir") variant_dir = val();
        else if (a == "--no-ahead") no_ahead = true;
        else if (a == "--legacy-prefill") legacy_prefill = true;
        else if (a == "--legacy-kernels") legacy_kernels = true;
        else if (a == "--draft-test") draft_test = true;
        else if (a == "--draft-check") draft_check = true;
        else if (a == "--mtp-probe") mtp_probe = true;
        else if (a == "--lanes") lanes = std::stoi(val());
        else if (a == "--eos") eos_ids = val();
        else if (a == "--serve") serve = true;
        else if (a == "--prompt-cache") cache_mb = std::stoi(val());
        else if (a == "--cache-check") cache_check = true;
        else if (a == "--fast-m") fast_m = true;
        else if (a == "--draft-screen") draft_screen = true;
        else die("unknown argument " + a);
    }
    if (kdir.empty()) kdir = std::filesystem::read_symlink("/proc/self/exe").parent_path().string();
    if (!gguf.empty() && std::filesystem::is_directory(gguf)) {  // --pack DIR: the one .gguf inside
        std::string found;
        for (const auto& f : std::filesystem::directory_iterator(gguf))
            if (f.path().extension() == ".gguf") {
                if (!found.empty()) die("more than one .gguf in " + gguf);
                found = f.path().string();
            }
        if (found.empty()) die("no .gguf in " + gguf);
        gguf = found;
    }
    if (gguf.empty() || (ids.empty() && prompts.empty() && !serve))
        die("usage: vj_m5n_engine --gguf M.gguf [--experimental-nano-rslora FILE.vjoverlay] --kernels DIR (--ids 1,2,3 [-n 8] [--dump DIR] | --prompts P.jsonl | --serve (request lines on standard input)) "
            "[--prompt-cache MB (per card; 0: off)] [--cache-check] "
            "[--spec off|mtp] [--chunk C] [--shortlist N] [--min-k 1] [--max-k 3 (--lanes: 1)] [--draft-test] [--mtp-probe] [--fast-m] [--draft-screen] "
            "[--eos ID,..] [--lanes N (1..8 chats in one step, greedy; with --prompts or --serve) [--spec mtp, up to 8 chats [--draft-check]]] "
            "[--step-opts up-wide,router-quick,up-wide8,router-split,router-quick1,up-wide1,pre-gemm,pre-router-gemm | none] "
            "[--variants \"NAME=step-opts;spec;max-k;no-ahead,profile|NAME2=..\" [--variant-dir DIR]] "
            "[--profile] [--host-kernarg] [--no-ahead] [--legacy-prefill] [--legacy-kernels] [--devices 0,1,2] [--layers N (parity on a truncated model)]");
    if (!overlay.empty() && (!snapshot_path.empty() || std::getenv("M5N_SESSION_DIR")))
        die("Nano rsLoRA: persisted snapshots/sessions cannot be shared across adapters");
    if (!overlay.empty() && layers != int(vm::kBlocks)) die("Nano rsLoRA requires the full trunk");
    if (spec != "off" && spec != "mtp") die("--spec off|mtp");
    const auto check_chunk = [](int c) {
        if (c < 1 || c > int(kMaxChunk)) die("chunk must be 1..32 (wider chunks are forbidden until the owner clears them)");
    };
    check_chunk(chunk);
    const auto devs = int_list(devices);
    if (devs.size() != R) die("--devices needs one entry per rank");
    if (layers < 1 || layers > int(vm::kBlocks)) die("--layers out of range");

    if (lanes < 1 || lanes > int(vm::kLaneMaxLanes)) die("--lanes 1..8");
    if (serve && (!prompts.empty() || !ids.empty() || !dump.empty() || !variants.empty() || draft_test || mtp_probe || cache_check || profile || legacy_prefill || legacy_kernels || chunk != int(kMaxChunk)))
        die("--serve: not with --prompts, --ids, --dump, --variants, --profile, --chunk, a test or a legacy path");
    if (cache_mb < -1) die("--prompt-cache: MB per card, 0 for none");
    const bool cache_given = cache_mb >= 0;
    if (!cache_given) cache_mb = serve ? 6144 : 0;
    if (retain && !cache_mb) die("--retain-two requires a prompt cache");
    if (cache_check && (!cache_mb || lanes > 1)) die("--cache-check needs --prompt-cache and one chat");
    if (serve && lanes == 1 && spec == "mtp") fast_m = draft_screen = true;  // the fastest settings measured for one chat
    const bool max_k_given = max_k != -1;
    if (!max_k_given) max_k = lanes > 1 ? 1 : int(vm::kMtpDepth);  // deeper drafts gained nothing with --lanes
#ifdef M5N_PACKED
    if(max_k==0 && lanes==10 && serve && spec=="mtp")min_k=0;
    else
#endif
    if (min_k < 0 || max_k < 1 || max_k > int(vm::kMtpDepth) || min_k > max_k) die("--min-k and --max-k: 0 <= min-k <= max-k, max-k 1.." + std::to_string(vm::kMtpDepth));
    if (lanes > 1 && max_k && min_k != 1) die("--min-k: not with --lanes");
    if (lanes > 1 && ((prompts.empty() && !serve) || !dump.empty() || mtp_probe || no_merge || no_overlap || legacy_prefill || legacy_kernels))
        die("--lanes needs --prompts and the default kernels; not with --dump, --mtp-probe, --no-merge, --no-overlap or --legacy-*");

    // --variants "NAME=step-opts;spec;max-k;flags|NAME2=..": the requests once per variant with one load of the weights,
    // the first variant again at the end. DIR/NAME.log gets what a run of its own would print; stdout only the summary lines.
    std::vector<Variant> vars;
    if (!variants.empty()) {
        if (lanes == 1) die("--variants needs --lanes");
        if (!step_opts.empty() || spec != "off" || max_k_given || no_ahead || profile)
            die("--variants: step-opts, spec, max-k, no-ahead and profile belong into the variants");
        vars = parse_variants(variants);
        for (const Variant& v : vars) if (v.max_k) spec = "mtp";  // load the draft block
    }
    if (lanes > 1 && spec == "mtp") {
        draft_screen = true;  // the only draft head for several chats
    }
    if ((draft_check || (lanes > 1 && draft_test)) && (lanes == 1 || spec != "mtp")) die("--draft-check and --draft-test with --lanes need --spec mtp");

    static Engine e;
    vjhsa::cards_owner = std::this_thread::get_id();
    const auto written = [] { if (std::fflush(stdout) || std::ferror(stdout)) die("cannot write the results"); };
    vjhsa::release_cards = [] {
        if (e.sys.release()) return;
        std::fflush(nullptr);
        std::_Exit(4);  // the cards were not released in order: no other exit code may hide that
    };
    struct AtReturn { ~AtReturn() { if (auto* f = vjhsa::release_cards) vjhsa::release_cards = nullptr, f(); } } at_return;
    e.lanes = uint32_t(lanes);
    if (kResident && (lanes != int(vm::kLaneMaxLanes) || !serve || spec != "mtp" || chunk != 32))
        die("long swarm requires --serve --lanes 8 --spec mtp --chunk 32");
    e.ctx_rows = (lanes >= 8 ? kCtxCap : 32768u) / uint32_t(lanes);
    e.legacy = legacy_kernels;
    if (topk < 1 || topk > int(mk::kAttnTopk)) die("--dsa-topk out of range");
    e.topk = uint32_t(topk);
    e.nblocks = uint32_t(layers);
    e.dump = dump;
    e.probe = mtp_probe;
    if (const char* v = std::getenv("VJ_M5N_SEQ_START")) e.seq = e.seq_done = e.seq_p = uint32_t(std::strtoul(v, nullptr, 0));  // test hook
    e.fast_prefill = !legacy_prefill;
    if (!kResident && (retain || !draft_map_file.empty())) die("host retention and draft map need the long swarm build");
    if (share_prefix && !retain) die("--share-prefix needs --retain-two");
    if (!snapshot_path.empty() && (!share_prefix || !cache_mb)) die("snapshot needs shared prefix and cache");
    e.snapshot.path=snapshot_path;
    e.snapshot.create=create_snapshot && !snapshot_path.empty();
    e.wide_verify=wide_verify || vm::kLaneMaxRows > 8;
    e.resting_int8=std::getenv("M5N_REST_INT8")!=nullptr;
    e.resting_ttl_sec=30;
#ifdef M5N_COW
    if (!wide_verify || snapshot_path.empty() || create_snapshot || topk!=int(mk::kAttnTopk))
        die("shared archive requires wide verification and read-only snapshot");
#endif
    e.share_prefix = share_prefix;
    e.retain = retain;
    if (!draft_map_file.empty()) {
        std::ifstream file(draft_map_file);
        if (!file) die("cannot open draft map");
        try { e.draft_map = vm::read_draft_map(file, vm::kVocab); }
        catch (const std::exception& ex) { die(ex.what()); }
        shortlist = int(e.draft_map.size());
        std::fprintf(stderr, "draft screen: %d frequency-selected rows, full target head unchanged\n", shortlist);
    }
    e.shortlist = uint32_t(shortlist);
    e.vram_kernarg = !host_kernarg;
    e.ar_system = ar_system;
    e.fence_all = fence_all;
    e.merge = !no_merge;
    e.overlap = !no_overlap;
    e.ahead = !no_ahead && !profile;  // recorded packets carry timing signals, so no speculation about them
    const auto set_tune = [](const std::string& v) {  // open,lat,out,up,ffn_down,down
        std::vector<int> t = int_list(v);
        if (t.size() == 6) t.push_back(1);  // down pieces of multi-row steps
        if (t.size() != 7 || (t[6] != 1 && t[6] != 2 && t[6] != 4) || *std::min_element(t.begin(), t.end()) < 1 || (t[5] != 1 && t[5] != 2 && t[5] != 4)) die("--tune: six or seven values");
#ifdef M5N_PACKED
        if (t[5] != 1 || t[6] != 1)
            die("--tune: packed experts require one reduction chunk for both single and batched rows");
#endif
        e.tune = {uint32_t(t[0]), uint32_t(t[1]), uint32_t(t[2]), uint32_t(t[3]), uint32_t(t[4]), uint32_t(t[5]), uint32_t(t[6])};
    };
    if (!tune.empty()) set_tune(tune);
    e.opt = parse_step_opts(step_opts, lanes > 1);
    for (const Variant& v : vars) {  // load() prepares what any of them uses
        e.opt |= v.opt;
    }
    if ((e.opt.up_wide8 || e.opt.router_split) && lanes == 1) die("--step-opts up-wide8 and router-split need --lanes");
    using Clock = std::chrono::steady_clock;
    auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    // A request line may also set, from there on, "tune", "merge", "overlap", "prequant", "half", "attn_down", "burst4",
    // "merge_m", "cells", "fast_m" (verify steps on the overlapped kernels, same tokens), "draft_screen" (drafts from the
    // whole vocabulary: 1-bit screen, exact logits of the candidates), "k" (fixed draft depth, 0 = adaptive) and "gate" (draft confidence decides, up to depth k or 3)
    // and "step_opts" (as --step-opts);
    // and for itself "chunk" (1..32), "spec" (off|mtp), "draft_test": 1, "profile": 1 and "dump": DIR (each defaults to the
    // command line), so that one load of the weights serves many measurements.
    std::deque<Req> reqs;
    if (serve) {
        std::vector<int> some;  // a first prompt of two chunks and a bit: warms up the launches, its result is not shown
        for (int i = 0; i < 70; ++i) some.push_back(1000 + i);
        reqs.push_back({});
        reqs.back().ids = some, reqs.back().max_new = 1;
    } else if (!prompts.empty()) {  // one JSON object per line: {"id": .., "ids": [..], "max_new": N}
        std::ifstream f(prompts);
        if (!f) die("cannot read " + prompts);
        std::string line;
        while (std::getline(f, line)) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            vm::Fields kv;
            if (!vm::parse_request(line, kv)) die("bad request line in " + prompts + ": " + line.substr(0, 120));
            const auto field = [&](const char* key) { return vm::text(kv, key); };
            std::string dump_dir, finals_file;
            if (!vm::path(kv, "dump", dump_dir) || !vm::path(kv, "finals", finals_file)) die("dump and finals take a plain string without escapes: " + line.substr(0, 120));
            if (!kv.count("id") || !kv.count("ids") || !kv.count("max_new") || kv["ids"].front() != '[') die("a request line needs id, ids and max_new: " + line.substr(0, 120));
            reqs.push_back({kv["id"], int_list(kv["ids"].substr(1, kv["ids"].size() - 2)),
                            std::stoi(field("max_new")), field("tune"), field("merge"),
                            field("overlap"), field("prequant"), field("half"), field("attn_down"), field("burst4"), field("merge_m"), field("cells"), field("chunk"), field("spec"), field("k"), field("gate"), field("profile"), dump_dir, field("draft_test"), finals_file, field("fast_m"), field("draft_screen"), field("step_opts"), field("cache")});
        }
    } else {
        reqs.push_back({"\"cli\"", int_list(ids), n, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}});
    }
    if (reqs.empty()) die("no request in " + prompts);
    const auto variant_log = [&](const Variant& v) {  // never through a link, never over an input
        const std::string path = variant_dir + "/" + v.name + ".log";
        std::error_code none;
        for (const std::string& in : {prompts, gguf}) if (std::filesystem::equivalent(path, in, none)) die("--variants: " + path + " is an input file");
        const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0644);
        std::FILE* f = fd < 0 ? nullptr : fdopen(fd, "w");
        if (!f) die("cannot write " + path);
        return f;
    };
    for (const Variant& v : vars) std::fclose(variant_log(v));  // no log of an earlier run may look like one of this run
    if (lanes > 1)  // the lanes share every setting, so a request brings none of its own
        for (const Req& q : reqs) {
            for (const std::string* v : {&q.tune, &q.merge, &q.overlap, &q.prequant, &q.half, &q.attn_down, &q.burst4, &q.merge_m, &q.cells, &q.spec, &q.k, &q.gate, &q.profile, &q.dump, &q.draft_test, &q.finals, &q.fast_m, &q.draft_screen, &q.step_opts})
                if (!v->empty()) die("--lanes: a request may only have id, ids, max_new, chunk and cache: " + q.id);
            if (q.ids.empty() || q.max_new < 1) die("empty prompt or max_new: " + q.id);
            if (q.ids.size() + size_t(q.max_new) > e.ctx_rows) die("--lanes: " + q.id + " needs more than the " + std::to_string(e.ctx_rows) + " positions of a lane");
        }
    // Buffers and the draft block are sized for the widest chunk and any speculative request.
    const int chunk_default = chunk;
    const std::string spec_default = spec;
    bool has_mtp = spec == "mtp";
    for (const Req& q : reqs) {
        if (!q.chunk.empty()) check_chunk(std::stoi(q.chunk)), chunk = std::max(chunk, std::stoi(q.chunk));
        if (!q.spec.empty() && q.spec != "off" && q.spec != "mtp") die("request spec off|mtp");
        has_mtp |= q.spec == "mtp";
        e.has_screen |= !q.draft_screen.empty() && q.draft_screen != "0";
    }
    const Engine::StepOpts opt_default = e.opt;
    for (const Req& q : reqs)
        if (!q.step_opts.empty()) {
            const Engine::StepOpts o = parse_step_opts(q.step_opts, false);
            if (o.up_wide8 || o.router_split) die("step_opts of a request: up-wide8 and router-split need --lanes");
            e.opt |= o;
        }
    e.use_mtp = has_mtp || mtp_probe;
    e.has_screen = (e.has_screen || draft_screen) && has_mtp;
    e.fast_opt = fast_m;
#ifdef M5N_PACKED
    e.attn_down = false;
    e.fast_opt = false;
#endif
    e.screen = draft_screen;
    e.cap = std::max<uint32_t>(vm::kMtpDepth + 1, uint32_t(chunk));
    if (lanes > 1) e.cap = std::max(e.cap, vm::kLaneMaxRows);
    if (e.heat.cards() < std::set<int>(devs.begin(), devs.end()).size()) die("heat guard: found fewer card sensors than cards in use");
    // From here SIGTERM and SIGINT end the run after the current step, or while loading after the current tensor. `timeout`
    // sends its signal twice, to the process and to its group, so a second one means nothing.
    struct sigaction on_stop{};
    struct stat st;
    if (!fstat(1, &st) && S_ISFIFO(st.st_mode)) stdout_pipe = fcntl(1, F_GETFL);
    on_stop.sa_handler = on_stop_signal;
    on_stop.sa_flags = 0;  // no restart: a write nobody reads must not hold the stop back
    for (int s : {SIGTERM, SIGINT}) sigaction(s, &on_stop, nullptr);
    std::signal(SIGPIPE, SIG_IGN);  // a reader that has gone must not end the run while the cards work
#ifdef M5N_PACKED
    if (e.topk < dwindow) die("draft window exceeds --dsa-topk");
#endif
    e.load(gguf, kdir, devs, profile, overlay);
#ifdef M5N_PACKED
    if (!e.snapshot.path.empty()) {
        const auto model = vm::session_model_key(e.L.g.path());
        const auto build = vm::session_build_key(true);
        if (model.empty() || build.empty()) die("snapshot identity unavailable");
        e.snapshot.binding =
            "Nano-ring-v2/" + model + "/" + build + "/" + std::to_string(ring) + "/" + std::to_string(dwindow);
    }
#endif
    if (kResident && cache_mb) {
        for (auto& s : e.r) {
            s.cache_slot = static_cast<uint8_t*>(s.q.alloc(e.slot_bytes(s) * (e.lanes + uint32_t(e.share_prefix))));
            s.cache_prev = e.f(s, D);
        }
        e.cache_slots = e.lanes;
        cache_mb = 0;
    }
    if (cache_mb) e.open_cache(uint32_t(cache_mb), devs, e.use_mtp);
    if (cache_given && cache_mb && !e.cache_pages) die("--prompt-cache: not enough free card memory");
    no_cool_down = serve;
    const std::vector<int32_t> eos_list = eos_ids.empty() ? std::vector<int32_t>{} : int_list(eos_ids);
    vm::LineSource input(STDIN_FILENO);
    if (serve) {  // warm up, then say that requests are welcome
        float margin;
        e.ahead = false;
        e.cache_use = true;
        for (int i = 0; i < 2; ++i) e.prefill(reqs[0].ids, uint32_t(chunk), &margin);
        e.cache_use = false;
        e.ahead = !no_ahead;
        reqs.clear();
#ifdef M5N_PACKED
        if(const char* root=std::getenv("M5N_PRIVATE")) {
            std::ifstream input(std::string(root)+"/private.bin",std::ios::binary);
            std::deque<Req> test;
            e.cache_use=true;
            for(int i=0;i<lanes;++i) {
                unsigned n=0;
                if(!input.read(reinterpret_cast<char*>(&n),4) || n<=Engine::boundary || n+64>e.ctx_rows)die("bad private input length");
                Req& q=test.emplace_back();
                q.id=std::to_string(i);
                q.max_new=64;
                q.ids.resize(n);
                if(!input.read(reinterpret_cast<char*>(q.ids.data()),4*n))die("short private input");
                e.set_lane(i);
#ifdef M5N_COLD
                if(!i && std::getenv("COLD_START")) {
                    e.fast_read=true;
                    e.index_mode=Engine::stacked;
                    const uint32_t first=std::stoul(std::getenv("COLD_START"));
                    if(first>Engine::boundary || first%32)die("bad start");
                    vm::PrefixFile file;file.path="read.prefix";
                    if(first){
                        Engine::Resting saved;saved.prefix.save(q.ids,first);
#ifdef M5N_PACKED
                        e.full_fixture = true;
                        if (!file.image(saved, false, e.layout(first))) die("bad read snapshot");
#else
                        if(!file.image(saved,false,e.layout(first)))die("bad read snapshot");
#endif
                        size_t j=0;
                        e.visit_resting(first, [&](void* ptr, size_t bytes) {
#ifdef M5N_PACKED
                            saved.restore(j++, ptr, bytes,
                                          [&](void* dst, void* src, size_t len) { e.import_plane(dst, src, len); });
#else
                            saved.restore(j++,ptr,bytes,[&](void* dst,void* src,size_t len){e.sys.to_device(dst,src,len);});
#endif
                        });
#ifdef M5N_PACKED
                        e.full_fixture = false;
                        e.resident[0] = std::move(saved.prefix);
#else
                        e.resident[0]=std::move(saved.prefix);
#endif
                    }
                    uint32_t offset=0;
                    auto t=Clock::now();
                    double pause=e.heat.paused_ms();
                    while(true){
                        int token=e.prefill_lane(0,q.ids,32,&offset);
                        double elapsed=std::chrono::duration<double>(Clock::now()-t).count();
                        if(offset%8192==0 || offset==Engine::boundary || elapsed>=116)
                            fprintf(stderr,"READ %u %u %.6f %.3f\n",first,offset,elapsed,e.heat.paused_ms()-pause);
                        if(token>=0)die("unexpected final cold row");
                        if(offset==Engine::boundary || elapsed>=116){
                            if(offset<Engine::boundary){e.record_state(0,true);e.flush();}
                            e.resident[0].save(q.ids,offset);
                            auto saved=e.capture(e.resident[0]);
                            if(!file.image(saved,true,e.layout(offset),true))die("failed read checkpoint");
                            fprintf(stderr,"SAVED %u\n",offset);
                            if(offset<Engine::boundary)return 0;
                            break;
                        }
                    }
                } else
#endif
                if(!i) {
                    vm::PrefixFile file;
                    file.path=std::string(root)+"/only.prefix";
                    Engine::Resting saved;
                    saved.prefix.save(q.ids,Engine::boundary);
#ifdef M5N_PACKED
                    e.full_fixture = true;
                    if (!file.image(saved, false, e.layout())) die("private digest mismatch");
#else
                    if(!file.image(saved,false,e.layout()))die("private digest mismatch");
#endif
                    size_t j=0;
                    e.visit_resting(Engine::boundary, [&](void* ptr, size_t bytes) {
#ifdef M5N_PACKED
                        saved.restore(j++, ptr, bytes,
                                      [&](void* dst, void* src, size_t len) { e.import_plane(dst, src, len); });
#else
                        saved.restore(j++,ptr,bytes,[&](void* dst,void* src,size_t len){e.sys.to_device(dst,src,len);});
#endif
                    });
#ifdef M5N_PACKED
                    e.full_fixture = false;
                    e.resident[i] = std::move(saved.prefix);
#else
                    e.resident[i]=std::move(saved.prefix);
#endif
                } else if(!e.clone_prefix(q.ids))die("private fixture prefix mismatch");
                std::fprintf(stderr,"private copy lane %d rows %zu\n",i,e.resident[i].tokens.size());
            }
            e.set_lane(0);
            const char* probeMode=std::getenv("M5N_MEASURE");
            std::string mode=probeMode?probeMode:"pi";
            if (mode == "teacher") {
                e.index_mode = std::getenv("M5N_STACKED") ? Engine::stacked : Engine::exact;
                e.fast_read = std::getenv("M5N_FAST_READ") != nullptr;
                auto teacher = [&](unsigned width, std::string name) {
                    if (width < 1 || width > 3 || test.size() != 10 || width * 10 > vm::kLaneMaxRows) die("teacher width");
                    int ref[10][64];
                    std::ifstream tr("truth.i32", std::ios::binary);
                    if (!tr.read((char*)ref, sizeof ref) || tr.peek() != EOF) die("reference length");
                    for (auto& answer : ref)
                        for (int id : answer)
                            if (unsigned(id) >= vm::kVocab) die("reference token");
                    if (std::filesystem::exists(name + ".f32")) die("teacher trace already exists");
                    std::ofstream out(name + ".f32", std::ios::binary);
                    if (!out) die("create logit capture");
                    size_t got = 0, total = 0;
                    std::vector<std::vector<float>> v(3);
                    auto read = [&](unsigned rows) {
                        for (unsigned k = 0; k < 3; k++) {
                            auto& rank = e.r[k];
                            if (rank.out.rows != vm::kVocabSplit[k]) die("head shards");
                            v[k].resize(size_t(rank.out.rows) * rows);
                            e.sys.from_device(v[k].data(), rank.logits, v[k].size() * 4);
                        }
                    };
                    auto one = [&](int i, int t, unsigned row, int token) {
                        uint32_t meta[2] = {uint32_t(i), uint32_t(t)};
                        out.write((char*)meta, sizeof meta);
                        int best = -1, n = 0;
                        float max = -INFINITY;
                        for (unsigned k = 0; k < 3; k++) {
                            unsigned len = e.r[k].out.rows;
                            float* x = v[k].data() + row * len;
                            out.write((char*)x, len * 4);
                            for (unsigned j = 0; j < len; ++j) {
                                if (!std::isfinite(x[j])) die("nonfinite full logits");
                                if (x[j] > max) {
                                    max = x[j];
                                    best = n + j;
                                }
                            }
                            n += int(len);
                        }
                        if (n != vm::kVocab || best != token || !out) die("logit argmax or file");
                        got += token == ref[i][t];
                        ++total;
                    };
                    e.flush();
                    for (int i = 0; i < 10; i++) {
                        int t = e.prefill_lane(i, test[i].ids, 32);
                        if (e.cached != Engine::boundary) die("uncached reference prefill");
                        read(1);
                        one(i, 0, 0, t);
                    }
                    e.set_lane(0);
                    for (unsigned t = 1; t < 64; t += width) {
                        unsigned w = std::min(width, 64 - t);
                        std::vector<vm::LaneRow> rows;
                        std::vector<int> tok;
                        for (int i = 0; i < 10; i++)
                            for (unsigned j = 0; j < w; j++) {
                                rows.push_back({uint32_t(i), uint32_t(test[i].ids.size() + t + j - 1)});
                                tok.push_back(ref[i][t + j - 1]);
                            }
                        e.stay_cool();
                        auto result = e.step_rows(rows, tok, {});
                        read(rows.size());
                        for (size_t j = 0; j < rows.size(); j++)
                            one(j / w, t + j % w, j, result.at(j));
                    }
                    out.close();
                    if (!out || total != 640) die("teacher length");
                    fprintf(stderr, "TEACH %s width %d top1 %zu/%zu pause %.0f\n", name.c_str(), width, got, total,
                            e.heat.paused_ms());
                };
                for (unsigned w = 1; w <= 3; ++w)
                    teacher(w, "teacher" + std::to_string(w * 10));
                return 0;
            }
            if(mode=="final"){
                e.index_mode=std::getenv("M5N_STACKED")?Engine::stacked:Engine::exact;
                e.fast_read=std::getenv("M5N_FAST_READ")!=nullptr;
                for(int d:{0,1}){
                    fprintf(stderr,"rollback trace %d\n",d);
                    serve_lanes(e,test,lanes,eos_list,32,d,false,false,stderr);
                }
                mode="pi";
            }
            if(mode=="arms"||mode=="tags"||mode=="finish"||mode=="shapes") {
                std::vector<std::vector<int>> oracle(10);
                const auto arm=[&](const char* name,int width,int steps,bool profile,int flag) {
                    const int count=std::min(width,10), run=width/count;
                    e.abl=0;
                    e.index_mode=flag==4?Engine::coarse:flag==5?Engine::cross:flag==6?Engine::stacked:Engine::exact;
                    std::vector<vm::LaneRow> rows;
                    std::vector<int> tok;
                    for(int i=0;i<count;++i){
                        const auto t=e.prefill_lane(i,test[i].ids,32);
                        if(oracle[i].empty())oracle[i].push_back(t);
                        for(int j=0;j<run;++j)rows.push_back({uint32_t(i),uint32_t(test[i].ids.size()+j)});
                    }
                    e.set_lane(0);
                    e.abl=flag;
                    e.dense_bytes=0;
                    for(auto& rank:e.r)rank.q.set_profile(profile);
                    const double cool=e.heat.paused_ms();
                    const auto t=Clock::now();
                    int diff=0;
                    for(int j=0;j<steps;++j){
                        e.stay_cool();
                        tok.clear();
                        for(int i=0;i<count;++i)for(int z=0;z<run;++z)tok.push_back(oracle[i].at(run*j+z));
                        auto out=e.step_rows(rows,tok,{});
                        for(int i=0;i<width;++i){
                            auto& ref=oracle[i/run];
                            size_t pos=run*j+i%run+1;
                            if(ref.size()==pos)ref.push_back(out[i]);
                            else diff+=ref.at(pos)!=out[i];
                            rows[i].pos+=run;
                        }
                    }
                    e.flush();
                    double ms=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
                    std::fprintf(stderr,"ARM %s rows=%d steps=%d profile=%d wall=%.5f paused=%.1f diff=%d dense_bytes=%llu\n",name,width,steps,int(profile),ms/steps,e.heat.paused_ms()-cool,diff,(unsigned long long)e.dense_bytes/steps);
#ifdef M5N_TAGS
                    if(flag==7)for(auto& rank:e.r){
                        auto& q=rank.q;
                        for(auto& [key,v]:q.totals)fprintf(stderr,"TAG_MRI %d %u %s %.7f %llu\n",width,q.dev,key.c_str(),vegajet::ds41tagmri::ticks_to_ms(v)/steps,(unsigned long long)q.weights/steps);
                        q.totals.clear();q.weights=0;
                    }
#endif
                    if(profile)print_profile(e,stderr);
                    for(auto& rank:e.r)rank.q.set_profile(false);
                    e.abl=0;
                };
                arm("reference",10,mode=="finish"?96:64,false,0);
#if defined(M5N_TAGS) && defined(M5N_ONCE)
                if(mode=="shapes"){
                    for(int w:{8,10,20}){
                        for(int pass=0;pass<(w==8?1:3);++pass){
                            e.once=pass==1;
                            arm(e.once?"once":"base",w,32,false,0);
                            arm(e.once?"onceMRI":"baseMRI",w,32,false,7);
                        }
                    }
                    fprintf(stderr,"shape pause %.1f peak %.1f\n",e.heat.paused_ms(),e.heat.peak_junction());
                    return 0;
                }
#endif
#ifdef M5N_SUFFIX
                if(mode=="finish"){
#ifdef M5N_ONCE
                    for(int w:{10,20,30}){
                        if(w>int(vm::kLaneMaxRows))continue;
                        arm("stock",w,32,false,0);
                        e.once=true;
                        arm("ten",w,32,false,0);
                        arm("stack10",w,32,false,6);
                        arm("stackprofile",w,32,true,6);
                        e.once=false;
                        arm("stock2",w,32,false,0);
                    }
                    e.once=true;
#endif
                    for(int n:{6,8,10})for(int d:{0,1,-1,2,-2,3}){
                        std::deque<Req> group(test.begin(),test.begin()+n);
                        for(auto& q:group)q.max_new=80;
                        nano_force=d<0;nano_suffix=d==3;
                        e.index_mode=Engine::stacked;
                        fprintf(stderr,"GROUP %d %d\n",n,d);
                        serve_lanes(e,group,lanes,eos_list,32,d==3?2:std::abs(d),false,false,stderr);
                    }
                    nano_force=nano_suffix=false;
                    fprintf(stderr,"sweep pause %.1f peak %.1f\n",e.heat.paused_ms(),e.heat.peak_junction());
                    return 0;
                }
#endif
                for(int w:{8,10,20}){
                    arm("base",w,32,false,0);
                    arm("profile",w,32,true,0);
                }
                if(mode=="tags"){
                    for(int w:{8,10,20}){
                        arm("tags",w,32,false,7);
                        if(w!=8){
                            arm("capture",w,1,false,11);
                            arm("stacked",w,32,false,6);
                        }
                    }
                } else {
                for(int flag:{1,2,0,2,1,0})arm(flag==1?"anchor":flag==2?"no_snapshot":"oracle",20,32,false,flag);
                for(int w:{10,20}) {
                    arm("extra_tiles",w,32,false,3);
                    arm("base",w,32,false,0);
                    arm("coarse",w,32,false,4);
                    arm("cross",w,32,false,5);
                }
                e.index_mode=Engine::exact;
                for(auto& q:test)q.max_new=128;
                serve_lanes(e,test,lanes,eos_list,32,1,false,false,stderr);
                std::fprintf(stderr,"sweep pause %.1f peak %.1f\n",e.heat.paused_ms(),e.heat.peak_junction());
                return 0;
            }
            }
            if(mode=="profile"||mode=="suite") {
                std::vector<vm::LaneRow> rows;
                std::vector<int> tok;
                for(uint32_t i=0;i<e.lanes;++i){
                    tok.push_back(e.prefill_lane(i,test[i].ids,32));
                    rows.push_back({i,uint32_t(test[i].ids.size())});
                }
                e.set_lane(0);
                for(int pass=0;pass<2;++pass){
                    for(auto& rank:e.r)rank.q.set_profile(pass==1);
                    const auto t=Clock::now();
                    for(int j=0;j<24;++j){
                        e.stay_cool();
                        tok=e.step_rows(rows,tok,{});
                        for(auto& row:rows)++row.pos;
                    }
                    e.flush();
                    std::fprintf(stderr,"BUCKET 250007 profile=%d wall_ms %.4f\n",pass,std::chrono::duration<double,std::milli>(Clock::now()-t).count()/24);
                    if(pass)print_profile(e,stderr);
                }
                for(auto& rank:e.r)rank.q.set_profile(false);
            }
            if(mode=="recall"||mode=="first"||mode=="tags"||mode=="cold") {
                std::ifstream file(std::string(root)+"/recall.bin",std::ios::binary);
                for(auto& q:test){
                    uint32_t n=0;
                    if(!file.read(reinterpret_cast<char*>(&n),4) || n<1 || n>64)die("bad recall tail");
                    q.ids.resize(Engine::boundary+n);
                    if(!file.read(reinterpret_cast<char*>(q.ids.data()+Engine::boundary),4*n))die("short recall tail");
                    q.max_new=844;
                }
            }
            if(mode=="tags"||mode=="cold"){
                e.index_mode=Engine::stacked;
                for(int depth:{1,0}){
                    fprintf(stderr,"row probe depth %d\n",8+depth);
                    serve_lanes(e,test,lanes,eos_list,32,depth,false,false,stderr);
                }
                fprintf(stderr,"sweep pause %.1f peak %.1f\n",e.heat.paused_ms(),e.heat.peak_junction());
                return 0;
            }
            if(mode=="first") {
                serve_lanes(e,test,lanes,eos_list,32,1,false,false,stderr);
                return 0;
            }
            for(int d=0;d<8;++d) {
                if(mode=="pi" || (mode=="recall" && (d==1||d==2||d==3||d==7)))continue;
                e.index_mode=d==4?Engine::stride2:d==5?Engine::cross:d==6?Engine::coarse:d==7?Engine::original:Engine::exact;
                std::fprintf(stderr,"row probe depth %d\n",d);
                serve_lanes(e,test,lanes,eos_list,32,d<4?d:0,false,false,stderr);
            }
            if(mode=="recall"||mode=="profile")return 0;
            e.index_mode=Engine::exact;
        }
#endif
#if defined(M5N_TEN) && defined(M5N_COW)
        if (const char* path=std::getenv("M5N_PROBE_ROWS")) {
            e.archive_locked=true;
            std::ifstream probe(path,std::ios::binary);
            std::deque<Req> test;
            for(int i=0;i<lanes;++i) {
                uint32_t n=0;
                if(!probe.read(reinterpret_cast<char*>(&n),4) || n<=Engine::boundary || n+64>e.ctx_rows)die("bad row probe");
                Req& q=test.emplace_back();
                q.id=std::to_string(i);
                q.max_new=64;
                q.ids.resize(n);
                if(!probe.read(reinterpret_cast<char*>(q.ids.data()),4*n))die("short row probe");
            }
            for(int depth=0;depth<=3;++depth){
#ifdef M5N_RADIX
                e.index_mode=depth==1?Engine::stride2:depth==2?Engine::cross:Engine::exact;
#endif
                std::fprintf(stderr,"row probe depth %d\n",depth);
#ifdef M5N_RADIX
                serve_lanes(e,test,lanes,eos_list,32,depth==3?2:0,false,false,stderr);
#else
                serve_lanes(e,test,lanes,eos_list,32,depth,false,false,stderr);
#endif
            }
        }
#endif
#ifdef M5N_PACKED
        if(std::getenv("M5N_STACKED")){
            e.index_mode=Engine::stacked;
            e.fast_read=std::getenv("M5N_FAST_READ")!=nullptr;
            fprintf(stderr,"Nano coarse and cross-layer selection. Fast prefill %d\n",int(e.fast_read));
        }
#endif
        std::printf("VJ_M5N_READY {\"wire_prefix\":1,\"tail_ok\":1,\"lanes\":%d,\"positions\":%u,\"cache_pages\":%u,\"cache_checkpoints\":%u,\"nano_r5d\":\"%s\",\"native_profile\":\"%s\"}\n", lanes, e.ctx_rows, e.cache_pages, e.cache_slots, e.L.adapter.arm().c_str(), e.int8_rows ? "turbo" : "q8");
        std::fflush(stdout);
    }
#ifdef M5N_DIFF8
    {
        e.ahead=false;
        e.cache_use=true;
        for (uint32_t n : {8192u,250007u}) {
            e.resident={}; e.common={}; e.resting.clear();
            std::ifstream file("fixture.ids",std::ios::binary);
            std::vector<int> input(n),tok;
            if (!file.read(reinterpret_cast<char*>(input.data()),n*sizeof(int))) die("short fixture");
            std::vector<vm::LaneRow> rows;
            for (uint32_t i=0;i<8;i++) {
                input.back()=1000+i;
                if(n>8192 && !i){ e.set_lane(0); e.exchange_resting(input); if(!e.resident[0].match(input))die("missing fixture"); }
                tok.push_back(e.prefill_lane(i,input,32));
                if (n>8192 && e.cached!=249984) die("missed root");
                rows.push_back({i,n});
            }
            e.set_lane(0);
            for (int pass=0; pass<2; ++pass) {
                for(auto& rank:e.r) rank.q.set_profile(pass==1);
                const auto t=std::chrono::steady_clock::now();
                for(int j=0;j<24;++j){
                    e.stay_cool();
                    tok=e.step_rows(rows,tok,{});
                    for(auto& row:rows) ++row.pos;
                }
                e.flush();
                std::fprintf(stderr,"BUCKET %u profile=%d wall_ms %.4f\n",n,pass,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/24);
                if (pass) print_profile(e,stderr);
            }
            for(auto& rank:e.r) rank.q.set_profile(false);
        }
        return 0;
    }
#endif
#ifdef M5N_COW
    e.archive_locked=true;
#endif
    if (lanes > 1) {
        if (e.tune.down != e.tune.down_m) die("--lanes: tune.down and tune.down_m must be equal, or the sums differ from a chat alone");
        if (!e.fast_ready()) die("--lanes: needs bf16 routers");
        for (const Variant& v : vars) {
            e.drop_recorded();
            e.set_lane(0);
            e.clear_cells();
            e.opt = v.opt, e.ahead = v.ahead;
            e.use_mtp = v.max_k > 0;
            e.lane_prev = {};
            e.pcache = vm::PromptCache(e.cache_pages, e.cache_slots);  // every variant starts without one
            e.heat.new_peak();
            for (auto& s : e.r) s.q.set_profile(v.profile);
            std::FILE* f = variant_log(v);
            std::fprintf(f, "VJ_M5N_VARIANT %s=%s\n", v.name.c_str(), v.text.c_str());
            std::printf("VJ_M5N_VARIANT %s=%s\n", v.name.c_str(), v.text.c_str());
            std::fflush(stdout);
            serve_lanes(e, reqs, lanes, eos_list, chunk_default, v.max_k, draft_test && v.max_k, draft_check && v.max_k, f);
            const bool unwritten = std::ferror(f);
            if (std::fclose(f) || unwritten) die("cannot write the log of " + v.name);
        }
        if (!vars.empty()) return 0;
        serve_lanes(e, reqs, lanes, eos_list, chunk_default, spec == "mtp" ? max_k : 0, draft_test, draft_check, stdout, serve ? &input : nullptr);
        written();
        return 0;
    }
    e.opt = opt_default;
    // Measured acceptance and step times carry over between requests.
    vm::SpecConfig cfg;
    cfg.min_k = min_k;
    cfg.max_k = max_k;
    if (serve) cfg.min_k = cfg.max_k = max_k;  // the confidence gate picks the depth
    vm::AdaptiveK policy(cfg);
    // The two draft heads have different margins (best token against the second of the vocabulary, or against the best of
    // the other cards' shortlists), so each has its own table.
    vm::DraftGate gates[2] = {vm::DraftGate(false), vm::DraftGate(true)};  // by draft head
    int cache_wrong = 0;
    bool gated = serve;
    bool warm = serve;
    std::vector<int> ended;  // --serve: the last chat with its answer, stored while no request waits
    const auto next_request = [&](size_t i) {
        if (!serve) return i < reqs.size();
        if (!ended.empty() && !input.pending() && e.cache_pages) {
            e.stop_prompt = [&] { return input.pending(); };
            e.cache_use = true;
            e.drop_recorded();
            e.prefill(ended, vm::kCacheChunk, nullptr);
            e.stop_prompt = nullptr;
        }
        ended.clear();
        reqs.clear();
        reqs.emplace_back();
        return read_serve(input, true, e.ctx_rows, reqs.back());
    };
    for (size_t at = 0; next_request(at); ++at) {
        const Req& q = reqs[serve ? 0 : at];
        if (q.ids.empty() || q.max_new < 1) die("empty prompt or max_new");
        cool_down();
        float margin = 0;
        e.drop_recorded();  // recorded with the previous request's settings
        if (!q.tune.empty()) e.clear_cells(), set_tune(q.tune);  // tune.down_m can change the launch that writes a layout
        if (!q.merge.empty()) e.merge = q.merge != "0";
        if (!q.overlap.empty()) e.overlap = q.overlap != "0";
        if (!q.prequant.empty()) e.prequant = q.prequant != "0";
        if (!q.half.empty()) e.half = q.half != "0";
        if (!q.attn_down.empty()) e.attn_down = q.attn_down != "0";
        if (!q.burst4.empty()) e.burst4 = q.burst4 != "0";
        if (!q.cells.empty()) e.cells = q.cells != "0";
        if (!q.merge_m.empty()) e.merge_m = q.merge_m != "0";
        if (!q.fast_m.empty()) e.fast_opt = q.fast_m != "0";
        if (!q.draft_screen.empty()) e.screen = q.draft_screen != "0";
        if (!q.step_opts.empty()) e.clear_cells(), e.opt = parse_step_opts(q.step_opts, false);
        spec = q.spec.empty() ? spec_default : q.spec;
        e.use_mtp = spec == "mtp" || mtp_probe;
        if (!q.k.empty()) {
            const int k = std::stoi(q.k);
            cfg.min_k = k ? k : min_k, cfg.max_k = k ? k : max_k;
            policy = vm::AdaptiveK(cfg);
        }
        if (!q.gate.empty()) {
            gated = q.gate != "0";
            if (gated && q.k.empty()) cfg.min_k = cfg.max_k = max_k, policy = vm::AdaptiveK(cfg);
        }
        chunk = q.chunk.empty() ? chunk_default : std::stoi(q.chunk);
        const bool timed = q.profile.empty() ? profile : q.profile != "0";
        const bool dtest = (q.draft_test.empty() ? draft_test : q.draft_test != "0") && spec == "mtp";
        e.dump = q.dump.empty() ? dump : q.dump;
        if (spec == "mtp" && !(e.merge && e.merge_m)) die("mtp: needs merge and merge_m, or the sums of a verify step differ from raw decode");
        if (spec == "mtp" && e.tune.down != e.tune.down_m) die("mtp: tune.down and tune.down_m must be equal, or the sums of a verify step differ from raw decode");
        if (spec == "mtp" && e.fast_opt && !e.fast_ready()) die("fast_m: needs merge, merge_m, cells, half, overlap and bf16 routers");
        e.finals.clear();  // set after the warm-up below
        e.ahead = !no_ahead && !timed;
        for (auto& s : e.r) s.q.set_profile(false);  // warm-up and reference runs stay out of the totals
        if (!warm && e.dump.empty()) {  // first-launch costs stay out of the timings
            e.prefill(q.ids, uint32_t(chunk), &margin);
            warm = true;
            cool_down();
        }
        if (!q.finals.empty()) {
            if (dtest || mtp_probe || !e.dump.empty()) die("finals: not with draft_test, --mtp-probe or dump");
            const int fd = open(q.finals.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);  // never touches a file that exists
            if (fd < 0) die("finals: cannot create a new file " + q.finals + " (it must not exist yet)");
            close(fd);
        }
        const uint64_t fast0 = e.fast_steps;
        const double paused0 = e.heat.paused_ms();
        e.finals = q.finals;  // the measured prompt only: cleared again right after its prefill
        std::vector<int> truth;
        if (dtest) {  // raw greedy of this same engine
            truth.push_back(e.prefill(q.ids, uint32_t(chunk), &margin));
            while (int(truth.size()) < q.max_new) truth.push_back(e.step(truth.back(), &margin));
            cool_down();
        }
        for (auto& s : e.r) s.q.set_profile(timed);
        const auto t0 = Clock::now();
        const double paused1 = e.heat.paused_ms();
        e.cache_use = q.cache != "0";
        const int first = e.prefill(q.ids, uint32_t(chunk), &margin);
        e.cache_use = false;
        const uint32_t cached = e.cached;
        e.finals.clear();
        const auto t1 = Clock::now();
        const double paused2 = e.heat.paused_ms();
        if (timed) {  // the prompt alone; the totals of the whole request follow at its end
            std::fprintf(stderr, "=== PROFILE %s prefill ===\n", q.id.c_str());
            print_profile(e, stderr);
        }
        if (cache_check && q.cache != "0") {  // the same prompt without the cache must leave the same bytes and logits
            const float m = margin;
            const uint32_t n = uint32_t(q.ids.size());
            const auto a = e.prompt_state(n);
            const int cold = e.prefill(q.ids, uint32_t(chunk), &margin);
            const auto b = e.prompt_state(n);
            size_t differ = 0;
            for (size_t i = 0; i < b.size(); ++i) differ += a[i] != b[i];
            const bool same = !differ && a.size() == b.size() && cold == first && m == margin;
            cache_wrong += !same;
            std::printf("cache-check %s %s cached %u of %u tokens, %zu of %zu bytes differ, token %d and %d, margin %.6f and %.6f\n", q.id.c_str(),
                        same ? "PASS" : "FAIL", cached, n, differ, b.size(), first, cold, double(m), double(margin));
            e.cache_use = true;  // go on from the cached state
            if (e.prefill(q.ids, uint32_t(chunk), &margin) != first) ++cache_wrong, std::printf("cache-check %s FAIL: another token the second time\n", q.id.c_str());
            e.cache_use = false;
        }
        const auto td = Clock::now();
        std::vector<int> gen{first};
        vm::SpecStats st;
        std::string stages;
        if (spec == "mtp") {
            SpecBackend be{e};
            if (dtest) be.truth = &truth;
            const auto got = vm::spec_decode(be, first, size_t(q.max_new), eos_list, policy, st,
                                             [&] { return ms(t0, Clock::now()) - e.heat.paused_ms(); }, gated ? &gates[e.screen] : nullptr);
            gen.assign(got.begin(), got.end());
            char part[80];
            std::snprintf(part, sizeof part, ",\"draft_runs\":%u,\"draft_ms\":%.3f", be.drafts_run, be.draft_ms);
            stages = part;
            for (int m = 1; m <= vm::kMtpDepth + 1; ++m)
                if (be.verifies[m]) std::snprintf(part, sizeof part, ",\"verify%d\":[%u,%.3f]", m, be.verifies[m], be.verify_ms[m] / be.verifies[m]), stages += part;
            if (dtest)
                std::printf("draft-test %s %s\n", q.id.c_str(), gen == truth ? "PASS: speculative ids match raw" : "FAIL: ids differ from raw");
        } else {
            if (!serve) std::printf("step 0 token %d margin %.3f\n", first, margin);
            while (int(gen.size()) < q.max_new && std::find(eos_list.begin(), eos_list.end(), gen.back()) == eos_list.end()) {
                const int next = e.step(gen.back(), &margin);
                if (!serve) std::printf("step %zu token %d margin %.3f\n", gen.size(), next, margin);
                gen.push_back(next);
            }
            st.k_hist[0] = gen.size() - 1;
        }
        const auto t2 = Clock::now();
        std::string out;
        for (size_t i = 0; i < gen.size(); ++i) out += (i ? "," : "") + std::to_string(gen[i]);
        std::printf("VJ_M5N_RESULT {\"id\":%s,\"prompt_tokens\":%zu,\"chunk\":%d,\"spec\":\"%s\",\"prefill_ms\":%.3f,\"ids\":[%s],"
                    "\"decode_ms\":%.3f,\"drafted\":%llu,\"accepted\":%llu,\"k_hist\":[%llu,%llu,%llu,%llu],"
                    "\"tried\":[%llu,%llu,%llu],\"hit\":[%llu,%llu,%llu],\"paused_ms\":%.0f,\"peak_c\":%.0f,\"fast_m\":%d,\"fast_steps\":%llu,\"draft_screen\":%d,\"cached_tokens\":%u%s}\n",
                    q.id.c_str(), q.ids.size(), chunk, spec.c_str(), ms(t0, t1) - (paused2 - paused1), out.c_str(), ms(td, t2) - (e.heat.paused_ms() - paused2), (unsigned long long)st.drafted,
                    (unsigned long long)st.accepted, (unsigned long long)st.k_hist[0], (unsigned long long)st.k_hist[1],
                    (unsigned long long)st.k_hist[2], (unsigned long long)st.k_hist[3],
                    (unsigned long long)st.depth_tried[0], (unsigned long long)st.depth_tried[1], (unsigned long long)st.depth_tried[2],
                    (unsigned long long)st.depth_hit[0], (unsigned long long)st.depth_hit[1], (unsigned long long)st.depth_hit[2], e.heat.paused_ms() - paused0, e.heat.peak_junction(), int(e.fast_opt), (unsigned long long)(e.fast_steps - fast0), int(e.screen), cached, stages.c_str());
        if (serve && q.cache != "0") ended = q.ids, ended.insert(ended.end(), gen.begin(), gen.end());
        if (!st.log.empty() && !serve) {  // depth, margin, right: calibration data
            std::printf("VJ_M5N_GATE {\"id\":%s,\"unverified\":%llu,\"drafts\":[", q.id.c_str(), (unsigned long long)st.unverified);
            for (size_t i = 0; i < st.log.size(); ++i)
                std::printf("%s[%d,%.3f,%d]", i ? "," : "", st.log[i].depth + 1, double(st.log[i].margin), int(st.log[i].ok));
            std::printf("]}\n");
        }
        std::fflush(stdout);
        if (mtp_probe) {  // MTP block rows (token p, trunk h of p-1) for the oracle's mtp_step
            const uint32_t rows = uint32_t(std::min<size_t>(q.ids.size(), e.cap));
            e.prefill(std::vector<int>(q.ids.begin(), q.ids.begin() + rows), rows, &margin);
            std::vector<float> h_prev = e.h_rows;
            h_prev.insert(h_prev.begin(), D, 0.0f);
            h_prev.resize(size_t(rows) * D);
            for (auto& s : e.r) e.sys.to_device(s.hb[e.cur ^ 1], h_prev.data(), h_prev.size() * 4);
            e.mtp_run(q.ids.data(), rows, 0, [&](Rank& s) { return std::array<const float*, 2>{s.hb[e.cur ^ 1], s.hb[e.cur ^ 1] + D}; });
            e.flush();
            const auto h = e.get(e.r[0].h, size_t(rows) * D);
            e.tap("mtp_h_prev", h_prev, rows);
            e.tap("mtp_h", h, rows);
        }
        e.save();
        e.taps.clear();
        if (timed) {
            std::fprintf(stderr, "run %s\n", q.id.c_str());
            print_profile(e, stderr);
        }
    }
    written();
    if (cache_wrong) die("--cache-check: " + std::to_string(cache_wrong) + " differences");
    return 0;
}
