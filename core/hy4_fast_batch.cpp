// SPDX-License-Identifier: AGPL-3.0-only
// Host side of the Hy4-Flash M = 2..8 verify batch (VJ_HY4_FAST_BATCH=1): recognition of the bound Hy4 program,
// construction of the eight kernels' descriptors, and the per-chunk dispatch emission.
//
// The builder runs once per rank at setup, after the hybrid batch arena exists. It walks the bound program and
// replaces maximal runs that reproduce an exact M = 1 sequence with one launch each; a run it does not recognize keeps
// the existing per-token fallback, so VJ_HY4_FAST_BATCH=1 can only ever replace what it can reproduce.
//
// Every descriptor pointer is the *batch arena* token-0 address (batch_values + (value - values) * batch_M), the
// layout the hybrid batch already defines; a value's per-token stride is its own byte size, taken from the dataflow
// span of the op that reads / writes it (never from the VA alone: the value arena reuses one VA for values of different
// sizes across launches). Only Args::M and Args::pos0 change between chunks and nothing is uploaded per step.
#include "core/hy4_fast_batch.hpp"

#include "core/vm_engine.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace vegajet::hy4f {

const char* kernel_symbol(StepKind k) {
    switch (k) {
    case StepKind::Gemv: return "vj_hy4b_gemv";
    case StepKind::GemvW: return "vj_hy4b_gemv_w";
    case StepKind::Router: return "vj_hy4b_router";
    case StepKind::AbsorbKv: return "vj_hy4b_absorb_kv";
    case StepKind::Attend: return "vj_hy4b_attend";
    case StepKind::ValueGate: return "vj_hy4b_value_gate";
    case StepKind::Hc: return "vj_hy4b_hc";
    case StepKind::MoeIq: return "vj_vm_moe_iq_16_22_batch";
    case StepKind::Count: break;
    }
    return "";
}

uint32_t step_threads(StepKind k) {
    return (k == StepKind::Gemv || k == StepKind::GemvW || k == StepKind::Router) ? kGemvThreads : kThreads;
}

uint32_t step_grid(const Step& st, uint32_t M) {
    switch (st.kind) {
    case StepKind::Hc: // [post: M][mix: grid_x][norm: M]; a half may be absent
        return (st.hc_post ? M : 0u) + st.grid_x + (st.hc_pre ? M : 0u);
    case StepKind::AbsorbKv: // WGs [0, 8 * heads) absorb, then one workgroup per token
        return st.grid_x + M;
    case StepKind::Attend: // one workgroup per (token, head): blockIdx.x = m * heads + h
        return st.grid_x * M;
    case StepKind::ValueGate:
    case StepKind::Gemv:
    case StepKind::GemvW:
    case StepKind::Router:
    case StepKind::MoeIq:
    case StepKind::Count:
        break;
    }
    return st.grid_x;
}

void Plan::clear() {
    segments_.clear();
    arena_va = 0;
    arena_bytes = 0;
    sync_regions.clear();
    moe_wgs = kMoeDefaultWgs;
    for (size_t i = 0; i < kStepKinds; ++i) ko_[i] = 0;
}

const Segment* Plan::find(uint32_t op) const {
    size_t lo = 0, hi = segments_.size();
    while (lo < hi) { // segments_ is sorted by op_first and non-overlapping
        const size_t mid = lo + (hi - lo) / 2;
        const Segment& sg = segments_[mid];
        if (op < sg.op_first) {
            hi = mid;
        } else if (op >= sg.op_last) {
            lo = mid + 1;
        } else {
            return &sg;
        }
    }
    return nullptr;
}

bool Plan::set_kernel(StepKind k, uint64_t ko) {
    if (ko == 0) return false;
    ko_[static_cast<size_t>(k)] = ko;
    return true;
}

bool Plan::kernels_ready() const {
    for (const Segment& sg : segments_)
        for (const Step& st : sg.steps)
            if (ko_[static_cast<size_t>(st.kind)] == 0) return false;
    return true;
}

bool enabled() {
    const char* v = std::getenv("VJ_HY4_FAST_BATCH");
    return v && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

uint32_t moe_wgs_from_env() {
    const char* v = std::getenv("VJ_HY4_FAST_BATCH_WGS");
    if (!v || v[0] == '\0') return kMoeDefaultWgs;
    const long n = std::strtol(v, nullptr, 10);
    if (n < 2 || n > static_cast<long>(kMoeMaxWgs)) return kMoeDefaultWgs;
    return static_cast<uint32_t>(n);
}

} // namespace vegajet::hy4f

namespace vegajet::vmengine {
namespace {

using namespace vegajet::hy4f;

bool starts_with(const std::string& s, const char* prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && std::memcmp(s.data(), prefix, n) == 0;
}

// Write one descriptor into the arena image at `off` (64 B aligned by Ctx::alloc).
template <class T>
T* place(std::vector<uint8_t>& img, uint32_t off) {
    return reinterpret_cast<T*>(img.data() + off);
}

// Recognition context of one rank: the bound program, the per-op dataflow spans the hybrid batch already recorded,
// and the bump allocator of the device descriptor arena.
struct Ctx {
    const RankState* s = nullptr;
    const vmplan::TokenPlan* plan = nullptr;
    std::vector<uint32_t> op_launch;    // per prog_host op: its launch index
    std::vector<uint32_t> launch_first; // per launch: first op index
    std::vector<uint32_t> launch_ops;   // per launch: op count
    uint64_t batch_M = 0;
    std::vector<uint8_t> img;
    std::vector<std::pair<uint64_t, uint32_t>> sync_regions;
    std::string err;
    uint64_t base_va = 0; // arena VA of img[0]
    uint32_t off = 0;
    uint32_t merged_hc = 0; // Hc post / pre half merges (one fewer launch each)

    const vm::VjVmOpDesc& op(uint32_t i) const { return s->prog_host[i]; }
    std::string role(uint32_t i) const {
        const uint32_t li = op_launch[i];
        return plan->launches[li].roles[i - launch_first[li]];
    }
    bool fail(const std::string& why) {
        if (err.empty()) err = why;
        return false;
    }
    bool fail_op(uint32_t i, const std::string& why) { return fail("op " + std::to_string(i) + ": " + why); }

    uint32_t alloc(uint32_t bytes) {
        const uint32_t o = (off + 63u) / 64u * 64u;
        if (img.size() < size_t(o) + bytes) img.resize(size_t(o) + bytes, 0);
        off = o + bytes;
        return o;
    }

    bool in_values(uint64_t va) const { return va >= s->values && va < s->values + s->values_bytes; }

    // A value-arena pointer read or written by op `opi` -> its batch token-0 address plus its per-token byte stride.
    //
    // The stride MUST come from op `opi`'s own dataflow span, exactly as hy4_fb_copy / the batched GEMMs rebase it.
    // vmflow::allocate() is a first-fit interval allocator that reuses bytes ACROSS launches, so one VA is the base
    // of many values of different sizes over the program (L0.arq 3072 B, then L0.fu 6144 B, then L1.qr 4096 B, ...).
    // A program-wide "VA -> first size seen" map (the pass-31c code) hands a layer a stride that belongs to some other
    // layer's value: with a stride larger than the value, token m >= 1 lands in the NEXT value's batch slots, so the
    // concurrent WGs of one launch (the 4-job q_a / kv / k_pe / gate GEMV, absorb vs kv_token) write overlapping
    // bytes in a run-dependent order -> garbled AND non-deterministic tokens; with a smaller one the fallback / AR
    // consumers read token slots the fast kernel never wrote (stale bytes of the previous sweep). Token 0 is always
    // right (stride * 0), which is why the failure only shows from M >= 2.
    bool value(uint32_t opi, uint64_t va, const char* what, uint64_t* token0, uint32_t* stride) {
        if (!va) return fail_op(opi, std::string(what) + " is null");
        if (s->act && va >= s->act && va < s->act + s->act_bytes)
            return fail_op(opi, std::string(what) + " is the shared s.act scratch");
        if (!in_values(va)) return fail_op(opi, std::string(what) + " is not a value-arena pointer");
        if (opi >= s->op_spans.size()) return fail_op(opi, "no dataflow spans for this op");
        for (const auto& [base, bytes] : s->op_spans[opi]) {
            if (va < base || va >= base + bytes) continue;
            if (bytes == 0 || bytes > 0xffffffffull) return fail_op(opi, std::string(what) + " has no usable token stride");
            *token0 = s->batch_values + (base - s->values) * batch_M + (va - base); // == hy4_fb_copy's rebase, m = 0
            *stride = static_cast<uint32_t>(bytes);
            return true;
        }
        return fail_op(opi, std::string(what) + " is not one of this op's dataflow values");
    }
    // A shared (token-invariant) pointer that must not be inside the value arena.
    bool shared_ptr(uint64_t va, const char* what, uint64_t* out) {
        if (!va) return fail(std::string(what) + " is null");
        if (in_values(va)) return fail(std::string(what) + " is a per-token value the kernel reads once");
        *out = va;
        return true;
    }

    template <class T>
    bool side(uint32_t i, int slot, T* out, const char* what) {
        const vm::VjVmOpDesc& d = op(i);
        const uint64_t va = slot == 0 ? d.ptr0 : d.ptr1;
        if (!va || !s->side_va || va < s->side_va || va - s->side_va + sizeof(T) > s->side_host.size())
            return fail_op(i, std::string(what) + " is not in the side plane");
        std::memcpy(out, s->side_host.data() + (va - s->side_va), sizeof(T));
        return true;
    }

    uint64_t sync_block(uint32_t bytes) { // zero-initialized counters, re-zeroed at position 0 and after a refusal
        const uint32_t o = alloc(bytes);
        const uint64_t va = base_va + o;
        sync_regions.emplace_back(va, bytes);
        return va;
    }
    uint64_t partials() { return base_va + alloc(static_cast<uint32_t>(kHcPartialsBytes)); }
};

uint32_t rows_per_wg(uint32_t fmt) {
    if (fmt == kQ8Key) return kQ8KeyRowsPerWg;
    if (fmt == kBf16 || fmt == kF32) return kRouterRowsPerWg;
    return kGemvRowsPerWg;
}

// The batch lane layout that reproduces one dense GEMV of the program:
//   vj_hy4_mla_straight mat<8>           (attention q / gate / output projections) -> kQ8Block
//   vj_hy4_mla_straight key()            (attn_kv_a_mqa latent + rope)             -> kQ8Key
//   vj_hy4_straight_block Tile<...,0>    (FFN projections)                          -> kQ8Half
//   Genesis VJ_Q4_DOT8 / VJ_G3_S32 images                                           -> kW4 / kG3
bool q8_lane_fmt(Ctx& c, uint32_t i, bool attn_site, bool key_path, uint32_t* fmt) {
    const vm::VjVmOpDesc& d = c.op(i);
    switch (d.opcode) {
    case vm::GemvQ8Dp4a:
        *fmt = attn_site ? (key_path ? kQ8Key : kQ8Block) : kQ8Half;
        return true;
    case vm::GemvQ4Dot8:
        *fmt = kW4;
        return true;
    case vm::GemvQ4A8:
        if (!(d.flags & vm::Q3Weights)) return c.fail_op(i, "a VJ_Q4_A8 image has no batch lane layout");
        *fmt = kG3;
        return true;
    default: return c.fail_op(i, "opcode " + std::to_string(d.opcode) + " has no batch GEMV");
    }
}

// One GemvJob from one dense GEMV op of the program.
// When `stage_op != UINT32_MAX`, kStageRmsQ / kStageQuant read their input (and gamma/eps) from `stage_op`.
bool gemv_job(Ctx& c, uint32_t i, uint32_t stage, uint32_t fmt, GemvJob* j, uint32_t stage_op = UINT32_MAX) {
    const vm::VjVmOpDesc& d = c.op(i);
    std::memset(j, 0, sizeof *j);
    if (d.rows == 0 || d.cols == 0) return c.fail_op(i, "a GEMV job with no geometry");
    if (stage == kStageF32) {
        if (!d.ptr0 || !d.ptr1 || !d.ptr2) return c.fail_op(i, "a router GEMV job without weight/input/output");
        if (d.cols % 1024u != 0u || d.cols > kRouterMaxCols)
            return c.fail_op(i, "the router stages 1024 columns at a time");
        j->w = d.ptr0;
        j->s = 0;
        j->rows = d.rows;
        j->cols = d.cols;
        j->fmt = fmt;
        j->stage = stage;
        if (!c.value(i, d.ptr2, "the router output", &j->out, &j->out_st)) return false;
        if (!c.value(i, d.ptr1, "the router activation", &j->xa, &j->xa_st)) return false;
        if (!d.ptr3) return true; // no bias row
        // vj_hy4b_router reads bias[r] once for every token: it must be a token-invariant table.
        return c.shared_ptr(d.ptr3, "the router bias", &j->bias);
    }
    if (d.cols > kGemvMaxCols) return c.fail_op(i, "cols above the kernel's LDS budget");
    if (!d.ptr0 || !d.ptr1) return c.fail_op(i, "a GEMV job without a weight or scale plane");
    j->w = d.ptr0;
    j->s = d.ptr1;
    j->rows = d.rows;
    j->cols = d.cols;
    j->fmt = fmt;
    j->stage = stage;
    if (!c.value(i, d.ptr4, "the GEMV output", &j->out, &j->out_st)) return false;
    switch (stage) {
    case kStageQ8:
        if (!c.value(i, d.ptr2, "the GEMV activation", &j->xa, &j->xa_st)) return false;
        if (!c.value(i, d.ptr3, "the GEMV activation scales", &j->xb, &j->xb_st)) return false;
        return true;
    case kStageRmsQ: {
        if (d.cols != 1024u) return c.fail_op(i, "kStageRmsQ needs cols == 1024");
        const uint32_t ro = stage_op != UINT32_MAX ? stage_op : i;
        const vm::VjVmOpDesc& r = c.op(ro);
        const uint64_t x_ptr = stage_op != UINT32_MAX ? r.ptr0 : d.ptr2;
        const uint64_t g_ptr = stage_op != UINT32_MAX ? r.ptr1 : d.ptr3;
        if (stage_op != UINT32_MAX && (r.opcode != vm::RmsF32 || r.rows != 1u || r.cols != d.cols || r.ptr2 != 0u ||
                                       r.ptr3 != d.ptr2 || r.ptr4 != d.ptr3))
            return c.fail_op(i, "the fused RMS is not the 1-row Q8 producer of this GEMV's activation");
        if (!c.value(ro, x_ptr, "the RMS input", &j->xa, &j->xa_st)) return false;
        j->xb = 0;
        if (g_ptr) {
            if (!c.shared_ptr(g_ptr, "the RMS gamma", &j->xb)) return false;
        }
        j->xb_st = 0; // one gamma shared by every token
        j->eps = r.eps;
        return true;
    }
    case kStageQuant: {
        const uint32_t qo = stage_op != UINT32_MAX ? stage_op : i;
        const vm::VjVmOpDesc& q = c.op(qo);
        if (stage_op != UINT32_MAX && (q.opcode != vm::QuantizeF32 || (q.flags & vm::Sub4Activation) ||
                                       q.ptr1 != d.ptr2 || q.ptr2 != d.ptr3))
            return c.fail_op(i, "the fused QuantizeF32 is not the int8 producer of this GEMV's activation");
        const uint64_t x_ptr = stage_op != UINT32_MAX ? q.ptr0 : d.ptr2;
        if (!c.value(qo, x_ptr, "the f32 activation", &j->xa, &j->xa_st)) return false;
        return true; // xb / xb_st stay 0: the kernel quantizes xa itself
    }
    case kStageSwiglu: { // ActMulQ8 (plain SiLU, 512 wide) fused into the GEMV that reads its Q8 output
        if (stage_op == UINT32_MAX) return c.fail_op(i, "kStageSwiglu needs its ActMulQ8 op");
        const vm::VjVmOpDesc& a = c.op(stage_op);
        if (a.opcode != vm::ActMulQ8 || (a.flags & (vm::SwigluClamp | vm::GeGluActivation | vm::Sub4Activation)))
            return c.fail_op(stage_op, "only a plain SiLU int8 ActMulQ8 matches the batch act_stage");
        if (d.cols != 512u || a.cols != 512u || a.rows > 1u)
            return c.fail_op(i, "kStageSwiglu needs a 512-wide activation");
        if (a.ptr2 != d.ptr2 || a.ptr3 != d.ptr3)
            return c.fail_op(i, "the GEMV does not read the ActMulQ8 output");
        if (!c.value(stage_op, a.ptr0, "the SwiGLU gate", &j->xa, &j->xa_st)) return false;
        if (!c.value(stage_op, a.ptr1, "the SwiGLU up", &j->xb, &j->xb_st)) return false;
        return true;
    }
    default: return c.fail_op(i, "unsupported activation stage for a batch GEMV");
    }
}

// One vj_hy4b_gemv / vj_hy4b_gemv_w / vj_hy4b_router step from `n` dense GEMV ops of one activation stage.
bool gemv_step(Ctx& c, StepKind kind, const uint32_t* ops, const uint32_t* fmt, const uint32_t* stage, uint32_t n,
               Step* out, uint32_t stage_op = UINT32_MAX) {
    if (n == 0 || n > kMaxJobs) return c.fail("a GEMV batch of " + std::to_string(n) + " jobs");
    const uint32_t o = c.alloc(sizeof(GemvDesc));
    GemvDesc* d = place<GemvDesc>(c.img, o);
    d->njobs = n;
    uint32_t wg = 0;
    for (uint32_t k = 0; k < n; ++k) {
        GemvJob& j = d->job[k];
        if (!gemv_job(c, ops[k], stage[k], fmt[k], &j, stage_op)) return false;
        const uint32_t rpw = rows_per_wg(fmt[k]);
        const uint32_t nwg = (j.rows + rpw - 1u) / rpw;
        if (nwg == 0) return c.fail_op(ops[k], "a GEMV job no workgroup covers");
        j.wg0 = wg;
        j.wg1 = wg + nwg;
        wg += nwg;
    }
    d->grid = wg;
    out->kind = kind;
    out->desc_va = c.base_va + o;
    out->grid_x = wg;
    return true;
}

bool make_absorb(Ctx& c, uint32_t absorb_op, uint32_t kvnorm_op, uint32_t rope_op, uint32_t store_op, Step* out) {
    const vm::VjVmOpDesc& a = c.op(absorb_op);
    if (a.opcode != vm::MlaAbsorb) return c.fail_op(absorb_op, "not an MlaAbsorb");
    if ((a.aux0 & 0xffffu) != (a.aux0 >> 16u)) return c.fail_op(absorb_op, "MlaAbsorb needs one contiguous nope slice");
    if ((a.aux0 & 0xffffu) != 192u || a.cols != 512u)
        return c.fail_op(absorb_op, "the batch absorb is compiled for nope 192 -> kv_lora 512");
    AbsorbKvDesc d{};
    if (!c.value(absorb_op, a.ptr0, "MlaAbsorb.q", &d.q, &d.q_st)) return false;
    if (!c.value(absorb_op, a.ptr2, "MlaAbsorb.out", &d.out, &d.out_st)) return false;
    if (a.rows == 0 || a.rows > 22u) return c.fail_op(absorb_op, "the batch absorb runs 1..22 heads");
    if (d.q_st < a.rows * 192u * 4u || d.out_st < a.rows * 512u * 4u)
        return c.fail_op(absorb_op, "the absorb operands are narrower than heads x (192 | 512) f32");
    d.heads = a.rows;
    d.wf = a.ptr1;
    d.wq = a.ptr3;
    d.ws = a.ptr4; // non-zero selects the W4 nibble plane, as in the M = 1 kernel
    if (!d.wf && !d.wq) return c.fail_op(absorb_op, "MlaAbsorb without a weight plane");
    if (d.wf && d.wq) return c.fail_op(absorb_op, "MlaAbsorb with two weight planes");
    if (d.wf && (a.flags & vm::F16Weights)) return c.fail_op(absorb_op, "an FP16 absorb plane has no batch decode");

    const vm::VjVmOpDesc& n = c.op(kvnorm_op);
    if (n.opcode != vm::RmsF32 || n.rows != 1 || n.cols != 512u)
        return c.fail_op(kvnorm_op, "attn_kv_a_norm is not a one-row 512 RMS");
    if (!c.value(kvnorm_op, n.ptr0, "attn_kv_a_norm.x", &d.kv_in, &d.kv_in_st)) return false;
    if (!c.value(kvnorm_op, n.ptr2, "attn_kv_a_norm.out", &d.kv_out, &d.kv_out_st)) return false;
    if (n.ptr1) {
        if (!c.shared_ptr(n.ptr1, "attn_kv_a_norm.gamma", &d.kv_gamma)) return false;
    } else {
        d.kv_gamma = 0; // the norm-only variant
    }
    d.kv_eps = n.eps;

    const vm::VjVmOpDesc& r = c.op(rope_op);
    if (r.opcode != vm::QkNormRopeKv || !(r.flags & vm::SkipRms))
        return c.fail_op(rope_op, "the rotary key is not a SkipRms QkNormRopeKv");
    if (r.rows != 1u || r.cols != 64u || (r.ptr4 != 0u && r.ptr4 != 64u) || (r.ptr2 != 0u && r.ptr2 != r.ptr0))
        return c.fail_op(rope_op, "the rotary key is not one in-place 64-wide split-half rope");
    if (!c.value(rope_op, r.ptr0, "the rotary key", &d.rk, &d.rk_st)) return false;
    if (!c.shared_ptr(r.ptr3, "the rope table", &d.rope_freq)) return false;

    const vm::VjVmOpDesc& so = c.op(store_op);
    if (so.opcode != vm::PagedKvStore) return c.fail_op(store_op, "not a PagedKvStore");
    // kv_token converts the FP32 latent / rotary key to FP16 itself: the M = 1 store must do the same.
    if (!(so.flags & vm::F32KvInput) || (so.flags & vm::F32Cache))
        return c.fail_op(store_op, "the batch store needs FP32 inputs into an FP16 cache");
    vm::KvStoreDesc kd{};
    if (!c.side(store_op, 0, &kd, "KvStoreDesc")) return false;
    if (!kd.k_cache || !kd.v_cache || !kd.page_table) return c.fail_op(store_op, "KvStoreDesc without a paged cache");
    if (kd.pages != 1) return c.fail_op(store_op, "a multi-page KV layout has no batch store");
    if (kd.heads != 1u || kd.dim != 512u || kd.v_dim != 64u)
        return c.fail_op(store_op, "the batch store needs the 1 x 512 / 64 MLA cache");
    // The store must persist exactly what kv_token writes: the normed latent and the roped key.
    if (kd.k != n.ptr2 || kd.v != r.ptr0)
        return c.fail_op(store_op, "the stored k / v are not attn_kv_a_norm.out / the roped key");
    d.k_cache = kd.k_cache;
    d.v_cache = kd.v_cache;
    d.page_table = kd.page_table;
    d.page_tokens = kd.page_tokens;

    out->kind = StepKind::AbsorbKv;
    out->grid_x = kAbsorbWgsPerHead * d.heads;
    const uint32_t o = c.alloc(sizeof d);
    *place<AbsorbKvDesc>(c.img, o) = d;
    out->desc_va = c.base_va + o;
    return true;
}

bool make_attend(Ctx& c, uint32_t attend_op, uint32_t rope_op, uint32_t store_op, Step* out) {
    const vm::VjVmOpDesc& a = c.op(attend_op);
    if (a.opcode != vm::LatentAttention) return c.fail_op(attend_op, "not a LatentAttention");
    if (!(a.flags & vm::F16LatentCache)) return c.fail_op(attend_op, "the batch attention reads an FP16 latent cache");
    vm::LatentDesc ld{};
    if (!c.side(attend_op, 0, &ld, "LatentDesc")) return false;
    if (ld.rank != 512u || ld.rot_dim != 64u || ld.output_dim != 256u)
        return c.fail_op(attend_op, "the batch attention needs the 512 / 64 / 256 MLA geometry");
    if (ld.heads == 0 || ld.heads > 22u) return c.fail_op(attend_op, "the batch attention runs 1..22 heads");
    AttendDesc d{};
    if (!c.value(attend_op, ld.query, "LatentDesc.query", &d.query, &d.q_st)) return false;
    if (!c.value(attend_op, ld.rot_query, "LatentDesc.rot_query", &d.rot, &d.r_st)) return false;
    if (d.q_st < ld.heads * 2048u || d.r_st < ld.heads * 256u)
        return c.fail_op(attend_op, "the query operands are narrower than heads x (512 | 64) f32");
    if (!ld.latent || !ld.rot_key) return c.fail_op(attend_op, "LatentAttention without a latent cache");
    vm::KvStoreDesc kd{};
    if (!c.side(store_op, 0, &kd, "KvStoreDesc")) return false;
    if (ld.latent != kd.k_cache || ld.rot_key != kd.v_cache)
        return c.fail_op(attend_op, "the attention does not read the cache its own store writes");
    d.latent = ld.latent;
    d.rot_key = ld.rot_key;
    d.window = 0;
    d.sinks = 0;
    if (a.ptr1) { // AttnMaskDesc: sliding window / attention sinks / indexer block selection
        vm::AttnMaskDesc md{};
        if (!c.side(attend_op, 1, &md, "AttnMaskDesc")) return false;
        if (md.sel) return c.fail_op(attend_op, "a sparse-indexer selection has no batch attention");
        d.window = md.window;
        if (md.sinks) {
            if (!c.shared_ptr(md.sinks, "AttnMaskDesc.sinks", &d.sinks)) return false;
        }
    }
    const vm::VjVmOpDesc& r = c.op(rope_op);
    // vj_hy4b_attend applies the split-half rope (no RMS, no gamma) to the rotary query itself: the op it replaces
    // must be exactly that, on exactly that operand.
    if (r.opcode != vm::QkNormRopeKv || !(r.flags & vm::SkipRms))
        return c.fail_op(rope_op, "the rotary query is not a SkipRms QkNormRopeKv");
    if (r.ptr0 != ld.rot_query || (r.ptr2 != 0u && r.ptr2 != r.ptr0) || r.rows != ld.heads || r.cols != 64u ||
        (r.ptr4 != 0u && r.ptr4 != 64u))
        return c.fail_op(rope_op, "the rotary query rope is not heads x 64 in place on LatentDesc.rot_query");
    if (!c.shared_ptr(r.ptr3, "the query rope table", &d.rope_freq)) return false;
    d.heads = ld.heads;
    d.scale = ld.scale;
    out->kind = StepKind::Attend;
    out->grid_x = d.heads;
    const uint32_t o = c.alloc(sizeof d);
    *place<AttendDesc>(c.img, o) = d;
    out->desc_va = c.base_va + o;
    return true;
}

bool make_value_gate(Ctx& c, uint32_t attend_op, uint32_t gated_op, Step* out) {
    const vm::VjVmOpDesc& g = c.op(gated_op);
    if (g.opcode != vm::GatedNorm || !(g.flags & vm::GateOnly))
        return c.fail_op(gated_op, "the gated MLA value needs a GateOnly GatedNorm");
    vm::LatentDesc ld{};
    if (!c.side(attend_op, 0, &ld, "LatentDesc")) return false;
    if (!ld.value_proj) return c.fail_op(attend_op, "the value projection is not bound");
    if (g.ptr0 != ld.out) return c.fail_op(gated_op, "the gate does not consume the attention output");
    ValueGateDesc d{};
    if (!c.value(attend_op, ld.query, "LatentDesc.query", &d.query, &d.q_st)) return false;
    d.value_proj = ld.value_proj;
    if (!c.value(gated_op, g.ptr2, "the gate logits", &d.gate, &d.gate_st)) return false;
    if (!c.value(gated_op, g.ptr3, "the value Q8 codes", &d.q8, &d.q8_st)) return false;
    if (!c.value(gated_op, g.ptr4, "the value Q8 scales", &d.s8, &d.s8_st)) return false;
    d.heads = ld.heads;
    d.enc = c.op(attend_op).aux0; // kLatentValueQ8_0 (8) or the W4 nibble plane (4)
    if (d.enc != kValueEncQ8_0 && d.enc != kValueEncW4)
        return c.fail_op(attend_op, "value encoding " + std::to_string(d.enc) + " has no batch value projection");
    if (d.gate_st < d.heads * 256u * 4u || d.q8_st < d.heads * 256u || d.s8_st < d.heads * 8u * 4u)
        return c.fail_op(gated_op, "the gated value operands are narrower than heads x 256");
    out->kind = StepKind::ValueGate;
    out->grid_x = kAbsorbWgsPerHead * d.heads;
    const uint32_t o = c.alloc(sizeof d);
    *place<ValueGateDesc>(c.img, o) = d;
    out->desc_va = c.base_va + o;
    return true;
}

// The HC bridge's post half: [ResidualAddF32 (FFN with shared expert, fo = mu + sd)] + the site's RmsF32 + HcPost,
// fused by the kernel. kHcMla: post_mla over x. kHcFfn: post_ffn over x + add (needs the residual add).
bool make_hc_post(Ctx& c, uint32_t add_op, uint32_t rms_op, uint32_t post_op, uint32_t variant, Step* out) {
    const vm::VjVmOpDesc& r = c.op(rms_op);
    const vm::VjVmOpDesc& h = c.op(post_op);
    if (r.opcode != vm::RmsF32 || r.rows != 1 || r.cols != kHcHidden)
        return c.fail_op(rms_op, "the post norm is not a one-row 3072 RMS");
    if (r.ptr3 || r.ptr4 || !r.ptr2) return c.fail_op(rms_op, "the post norm is not a plain single-output norm");
    if (h.opcode != vm::HcPost || !(h.flags & vm::HcIndependent))
        return c.fail_op(post_op, "not an HcIndependent HcPost");
    if (h.ptr1 != r.ptr2) return c.fail_op(post_op, "HcPost does not consume the post norm");
    if ((variant == kHcFfn) != (add_op != UINT32_MAX))
        return c.fail("the FFN post half needs exactly the shared-expert residual add");
    const uint64_t sync_va = c.sync_block(64u);
    const uint64_t part_va = c.partials();
    const uint32_t o = c.alloc(sizeof(HcDesc));
    HcDesc* hd = place<HcDesc>(c.img, o);
    hd->sync = sync_va;
    hd->partials = part_va;
    HcPost& p = hd->post;
    p.add = 0;
    p.add_st = 0;
    if (add_op != UINT32_MAX) {
        const vm::VjVmOpDesc& ad = c.op(add_op);
        if (ad.opcode != vm::ResidualAddF32 || ad.ptr2 != r.ptr0)
            return c.fail_op(add_op, "the post norm does not read the shared-expert residual add");
        if (!c.value(add_op, ad.ptr0, "ResidualAddF32.x (mu)", &p.x, &p.x_st)) return false;
        if (!c.value(add_op, ad.ptr1, "ResidualAddF32.add (sd)", &p.add, &p.add_st)) return false;
        if (p.add_st < kHcHidden * 4u) return c.fail_op(add_op, "the residual addend is narrower than 3072 f32");
    } else {
        if (!c.value(rms_op, r.ptr0, "post_norm.x", &p.x, &p.x_st)) return false;
    }
    if (p.x_st < kHcHidden * 4u) return c.fail_op(rms_op, "the post norm input is narrower than 3072 f32");
    if (!c.shared_ptr(r.ptr1, "post_norm.gamma", &p.gamma)) return false;
    p.eps = r.eps;
    if (!c.value(post_op, h.ptr0, "HcPost.x", &p.hc, &p.hc_st)) return false;
    if (!c.value(post_op, h.ptr2, "HcPost.mixes", &p.mixes, &p.mixes_st)) return false;
    if (p.hc_st < kHcMixCols * 4u || p.mixes_st < kHcMixRows * 4u)
        return c.fail_op(post_op, "the HC stream / mixes are narrower than 4 x 3072 / 8 f32");
    if (!c.shared_ptr(h.ptr4, "HcPost.scale", &p.wsc)) return false;
    if (!c.shared_ptr(h.ptr3, "HcPost.base", &p.wbias)) return false;
    p.hc_eps = h.eps;
    float mag = 0.0f;
    std::memcpy(&mag, &h.aux0, 4);
    p.aux_f = mag;
    p.variant = variant;
    out->kind = StepKind::Hc;
    out->hc_post = static_cast<uint8_t>(variant);
    out->hc_pre = 0;
    out->grid_x = 0; // no mix stage in the post half
    out->desc_va = c.base_va + o;
    return true;
}

// The HC bridge's pre half: HcNorm + the 8 x 12288 mix + HcReduce + the site's RmsF32 -> Q8 (+F32).
bool make_hc_pre(Ctx& c, const uint32_t* ops, uint32_t variant, Step* out) {
    const vm::VjVmOpDesc& n = c.op(ops[0]);
    const vm::VjVmOpDesc& m = c.op(ops[1]);
    const vm::VjVmOpDesc& d = c.op(ops[2]);
    const vm::VjVmOpDesc& r = c.op(ops[3]);
    if (n.opcode != vm::HcNorm || !(n.flags & vm::HcFlat)) return c.fail_op(ops[0], "not an HcFlat HcNorm");
    if (n.rows != kHcStreams || n.cols != kHcHidden)
        return c.fail_op(ops[0], "the HC bridge is compiled for 4 streams x 3072");
    if (m.opcode != vm::GemvF32 || m.rows != kHcMixRows || m.cols != static_cast<uint32_t>(kHcMixCols) ||
        (m.flags & vm::Bf16Weights))
        return c.fail_op(ops[1], "the HC mix is not an 8 x 12288 F32 GEMV");
    if (d.opcode != vm::HcReduce || !(d.flags & vm::HcIndependent))
        return c.fail_op(ops[2], "not an HcIndependent HcReduce");
    if (r.opcode != vm::RmsF32 || r.rows != 1 || r.cols != kHcHidden || !(r.flags & vm::CanonicalQ8_1))
        return c.fail_op(ops[3], "the site norm is not a 3072-wide Q8 RMS");
    // The fused chain must be one dataflow chain: mix reads HcNorm.out, reduce reads the mixes, the norm the reduce.
    if (m.ptr1 != n.ptr2 || d.ptr1 != m.ptr2 || d.ptr0 != n.ptr0 || r.ptr0 != d.ptr2)
        return c.fail_op(ops[2], "the HC pre ops are not one HcNorm -> mix -> reduce -> norm chain");

    const uint64_t sync_va = c.sync_block(64u);
    const uint64_t part_va = c.partials();
    const uint32_t o = c.alloc(sizeof(HcDesc));
    HcDesc* hd = place<HcDesc>(c.img, o);
    hd->sync = sync_va;
    hd->partials = part_va;
    HcPre& p = hd->pre;
    if (!c.value(ops[0], n.ptr0, "HcNorm.x", &p.hc, &p.hc_st)) return false;
    if (!c.shared_ptr(m.ptr0, "the HC mix weight", &p.mixw)) return false;
    p.mixb = 0;
    if (m.ptr3) { // read as mixb[g] for every token: token-invariant only
        if (!c.shared_ptr(m.ptr3, "the HC mix bias", &p.mixb)) return false;
    }
    if (!c.value(ops[1], m.ptr2, "the HC mix output", &p.mixes, &p.mixes_st)) return false;
    if (!c.shared_ptr(d.ptr4, "HcReduce.scale", &p.red_scale)) return false;
    if (!c.shared_ptr(d.ptr3, "HcReduce.base", &p.red_bias)) return false;
    p.gamma = 0;
    if (r.ptr1) {
        if (!c.shared_ptr(r.ptr1, "the site norm gamma", &p.gamma)) return false;
    }
    p.y = 0;
    p.y_st = 0;
    if (r.ptr2) { // the normed f32 image: written by the FFN site, elided by the attention site
        if (!c.value(ops[3], r.ptr2, "the normed f32 site value", &p.y, &p.y_st)) return false;
    }
    if (!c.value(ops[3], r.ptr3, "the site Q8 codes", &p.q8, &p.q8_st)) return false;
    if (!c.value(ops[3], r.ptr4, "the site Q8 scales", &p.s8, &p.s8_st)) return false;
    if (p.hc_st < kHcMixCols * 4u || p.mixes_st < kHcMixRows * 4u || p.q8_st < kHcHidden ||
        p.s8_st < (kHcHidden / 32u) * 4u || (p.y && p.y_st < kHcHidden * 4u))
        return c.fail_op(ops[3], "an HC pre operand is narrower than the 4 x 3072 bridge");
    p.hc_eps = n.eps;
    p.red_eps = d.eps;
    p.rms_eps = r.eps;
    p.variant = variant;
    out->kind = StepKind::Hc;
    out->hc_post = 0;
    out->hc_pre = static_cast<uint8_t>(variant);
    out->grid_x = variant == kHcMla ? kHcMixWgsMla : kHcMixWgsFfn;
    out->desc_va = c.base_va + o;
    return true;
}

// The deduped routed-expert launch: routing + IQ2_XXS gate/up + clamped SwiGLU + IQ2_S down + combine.
// Per rank (TP = 3): gate / up are 512 rows (this rank's slice of the expert FFN) x cols (the 1536 latent), down is
// drows (the latent) x 512, and the combine is this rank's partial lm that the following ArTile sums.
constexpr uint32_t kIqTypeIq2Xxs = 16u, kIqTypeIq2S = 22u; // GGML type ids of the vj_vm_moe_iq_16_22 slabs
bool make_moe(Ctx& c, uint32_t router_op, uint32_t topk_op, uint32_t gate_op, uint32_t up_op, uint32_t act_op,
              uint32_t down_op, uint32_t combine_op, Step* out) {
    const vm::VjVmOpDesc& roi = c.op(router_op);
    const vm::VjVmOpDesc& k = c.op(topk_op);
    const vm::VjVmOpDesc& ac = c.op(act_op);
    const vm::VjVmOpDesc& cm = c.op(combine_op);
    if (roi.opcode != vm::GemvF32) return c.fail_op(router_op, "the router logits are not an F32 GEMV");
    if (roi.rows != kMoeExperts) return c.fail_op(router_op, "the batch MoE router is compiled for 512 experts");
    if (k.opcode != vm::MoeRouterTopK || k.aux0 != kMoeK) return c.fail_op(topk_op, "not a top-16 router");
    if (k.rows > 1u || k.cols != kMoeExperts) return c.fail_op(topk_op, "the top-16 is not one row of 512 experts");
    // route_token(): sigmoid probabilities, selection = prob + exp_probs_b, normalized weights, x expert_weights_scale.
    if (!(k.flags & vm::SigmoidRouter) || !(k.flags & vm::RouterNorm))
        return c.fail_op(topk_op, "the batch route is the normalized sigmoid router only");
    if (k.ptr0 != roi.ptr2) return c.fail_op(topk_op, "the top-16 does not read the router logits");
    if (ac.opcode != vm::ActMulF32) return c.fail_op(act_op, "not a clamped SwiGLU");
    if (cm.opcode != vm::MoeExpertCombine || cm.aux0 != kMoeK) return c.fail_op(combine_op, "not a top-16 combine");
    if (cm.ptr1) return c.fail_op(combine_op, "a combine with a fused shared-expert addend has no batch combine");
    for (const uint32_t opi : {gate_op, up_op, down_op}) {
        if (c.op(opi).opcode != vm::GemvIqPacked) return c.fail_op(opi, "not an IQ packed expert GEMV");
        if (!(c.op(opi).flags & vm::ExpertIndexed)) return c.fail_op(opi, "an IQ expert GEMV without ExpertIndexed");
    }
    vm::IqGemvDesc g{};
    vm::IqGemvDesc u{};
    vm::IqGemvDesc dn{};
    vm::VjExpertIqGemvDesc gs{};
    vm::VjExpertIqGemvDesc us{};
    vm::VjExpertIqGemvDesc ds{};
    if (!c.side(gate_op, 0, &g, "IqGemvDesc") || !c.side(up_op, 0, &u, "IqGemvDesc") ||
        !c.side(down_op, 0, &dn, "IqGemvDesc"))
        return false;
    if (!c.side(gate_op, 1, &gs, "VjExpertIqGemvDesc") || !c.side(up_op, 1, &us, "VjExpertIqGemvDesc") ||
        !c.side(down_op, 1, &ds, "VjExpertIqGemvDesc"))
        return false;
    if (g.type != kIqTypeIq2Xxs || u.type != kIqTypeIq2Xxs || dn.type != kIqTypeIq2S)
        return c.fail_op(gate_op, "the batch MoE decodes IQ2_XXS gate / up and IQ2_S down only");
    if (g.rows != kMoeRows || u.rows != g.rows || u.cols != g.cols)
        return c.fail_op(gate_op, "the batch MoE gate / up are compiled for 512 rows x one shared width");
    if (g.cols % 256u != 0u || g.cols == 0u || g.cols > 1536u)
        return c.fail_op(gate_op, "the MoE kernel stages 256 columns at a time");
    // down_unit() decodes two 256-blocks per row: down reads the 512-wide SwiGLU slab of its own expert slot.
    if (dn.cols != g.rows) return c.fail_op(down_op, "the down slab is not drows x 512 (the gate rows)");
    if (dn.rows == 0u || dn.rows > 4096u) return c.fail_op(down_op, "the down width is outside the MoE kernel");
    if (gs.experts != kMoeExperts || us.experts != kMoeExperts || ds.experts != kMoeExperts)
        return c.fail_op(gate_op, "the batch MoE is compiled for 512 experts");
    if (gs.k != kMoeK || us.k != kMoeK || ds.k != kMoeK) return c.fail_op(gate_op, "the selections are not top-16");
    if (!gs.scale_stride || !gs.sign_stride || !gs.index_stride) return c.fail_op(gate_op, "missing gate plane strides");
    if (!us.scale_stride || !us.sign_stride || !us.index_stride) return c.fail_op(up_op, "missing up plane strides");
    if (!ds.scale_stride || !ds.sign_stride || !ds.index_stride) return c.fail_op(down_op, "missing down plane strides");
    if (gs.x_stride || us.x_stride) return c.fail_op(gate_op, "gate / up must share one latent input");
    if (ds.x_stride && ds.x_stride != uint64_t(g.rows) * 4u)
        return c.fail_op(down_op, "the down activation slices are not [k][512] f32");
    // One dataflow chain: u -> gate/up -> SwiGLU -> down -> combine, all on the top-16's ids / weights.
    if (u.x != g.x || gs.ids != k.ptr1 || us.ids != k.ptr1 || ds.ids != k.ptr1)
        return c.fail_op(gate_op, "the expert GEMVs do not share the latent input and the top-16 ids");
    if (ac.ptr0 != g.y || ac.ptr1 != u.y || dn.x != ac.ptr2)
        return c.fail_op(act_op, "the SwiGLU is not gate/up -> down");
    if (cm.ptr0 != dn.y || cm.ptr2 != k.ptr2) return c.fail_op(combine_op, "the combine does not read down / weights");

    MoeBatchDesc d{};
    d.g_sc = g.scale_plane;
    d.g_sg = g.sign_plane;
    d.g_ix = g.index_plane;
    d.g_ss = gs.scale_stride;
    d.g_gs = gs.sign_stride;
    d.g_is = gs.index_stride;
    d.u_sc = u.scale_plane;
    d.u_sg = u.sign_plane;
    d.u_ix = u.index_plane;
    d.u_ss = us.scale_stride;
    d.u_gs = us.sign_stride;
    d.u_is = us.index_stride;
    d.d_sc = dn.scale_plane;
    d.d_sg = dn.sign_plane;
    d.d_ix = dn.index_plane;
    d.d_ss = ds.scale_stride;
    d.d_gs = ds.sign_stride;
    d.d_is = ds.index_stride;
    if (!d.g_sc || !d.g_sg || !d.g_ix || !d.u_sc || !d.u_sg || !d.u_ix || !d.d_sc || !d.d_sg || !d.d_ix)
        return c.fail("an expert plane is not bound");

    if (!c.value(router_op, roi.ptr2, "the router logits", &d.logits, &d.logits_st)) return false;
    if (d.logits_st < kMoeExperts * 4u) return c.fail_op(router_op, "the router logits are narrower than 512 f32");
    // The selection bias is MoeRouterTopK.ptr3 (exp_probs_b), NOT the router GEMV's bias: a GEMV bias is already
    // inside the logits (vj_hy4b_router adds it). pass-31c used roi.ptr3 here and a fixed 1.0 scale.
    d.bias = 0;
    if (k.ptr3) {
        if (!c.shared_ptr(k.ptr3, "the router selection bias", &d.bias)) return false;
    }
    if (!c.value(topk_op, k.ptr1, "the router selection", &d.ids, &d.ids_st)) return false;
    if (!c.value(topk_op, k.ptr2, "the router weights", &d.wts, &d.wts_st)) return false;
    if (!c.value(gate_op, g.x, "the MoE latent input", &d.x, &d.x_st)) return false;
    if (!c.value(act_op, ac.ptr2, "the routed SwiGLU output", &d.ea, &d.ea_st)) return false;
    if (!c.value(down_op, dn.y, "the routed down output", &d.ed, &d.ed_st)) return false; // IqGemvDesc.y, not ptr4
    if (!c.value(combine_op, cm.ptr3, "the routed combine output", &d.lm, &d.lm_st)) return false;
    d.rows = g.rows;
    d.cols = g.cols;
    d.drows = dn.rows;
    if (d.ids_st < kMoeK * 4u || d.wts_st < kMoeK * 4u) return c.fail_op(topk_op, "the selection is narrower than 16");
    if (d.ea_st < kMoeK * d.rows * 4u) return c.fail_op(act_op, "the SwiGLU output is not [k][rows] per token");
    if (d.ed_st < kMoeK * d.drows * 4u) return c.fail_op(down_op, "the down output is not [k][drows] per token");
    if (d.lm_st < d.drows * 4u) return c.fail_op(combine_op, "the combine output is narrower than drows");
    if (d.x_st < d.cols * 4u) return c.fail_op(gate_op, "the latent input is narrower than cols");

    d.sync = c.sync_block(kMoeSyncBytes);
    d.k = kMoeK;
    d.experts = kMoeExperts;
    d.aflags = ac.flags;
    d.route_flags = k.flags;
    d.aeps = ac.eps;
    d.route_eps = k.eps; // expert_weights_scale, applied exactly as router_topk does (when != 0 and != 1)
    out->kind = StepKind::MoeIq;
    out->grid_x = kMoeDefaultWgs; // overwritten with Plan::moe_wgs once the plan is committed
    const uint32_t o = c.alloc(sizeof d);
    *place<MoeBatchDesc>(c.img, o) = d;
    out->desc_va = c.base_va + o;
    return true;
}

// ---- program recognition --------------------------------------------------------------------------------------

struct AttnOps {
    uint32_t hc_norm = 0, mix = 0, reduce = 0, site_rms = 0;
    uint32_t q_a = 0, kv_lora = 0, kv_rope = 0, gate = 0;
    uint32_t q_a_norm = 0, kv_a_norm = 0, key_rope = 0;
    uint32_t q_b_nope = 0, q_b_rope = 0, q_rope = 0;
    uint32_t absorb = 0, store = 0, attend = 0, gated = 0, out = 0;
    uint32_t post_rms = 0, post_hc = 0;
};

bool match_attn(Ctx& c, const std::vector<uint32_t>& nb, AttnOps* o) {
    const auto code = [&](size_t i) { return c.op(nb[i]).opcode; };
    const auto role = [&](size_t i) { return c.role(nb[i]); };
    if (nb.size() != 21u && nb.size() != 22u)
        return c.fail("the attention launch has " + std::to_string(nb.size()) + " ops, not 21 / 22");
    const size_t post = nb.size() == 22u ? 20u : 19u; // 22: the launcher's ArTile sits before post_attention_norm
    if (nb.size() == 22u && code(19) != vm::ArTile)
        return c.fail_op(nb[19], "the extra op before post_attention_norm is not an ArTile");
    if (code(0) != vm::HcNorm) return c.fail_op(nb[0], "the attention launch does not open with HcNorm");
    if (code(16) != vm::LatentAttention) return c.fail_op(nb[16], "no LatentAttention in the attention launch");
    static const char* const kRole[5] = {"attn_q_a.weight", "attn_kv_a_mqa.weight@", "attn_gate.weight",
                                         "attn_q_b.weight@", "attn_output.weight"};
    static const uint32_t kIdx[5] = {4, 5, 7, 11, 18};
    for (int i = 0; i < 5; ++i)
        if (!starts_with(role(kIdx[i]), kRole[i])) return c.fail_op(nb[kIdx[i]], "unexpected projection role");
    if (!starts_with(role(6), "attn_kv_a_mqa.weight@")) return c.fail_op(nb[6], "the KV rope slice is not bound");
    if (!starts_with(role(12), "attn_q_b.weight@")) return c.fail_op(nb[12], "the q rope slice is not bound");
    if (!starts_with(role(1), "hc_attn_fn.weight")) return c.fail_op(nb[1], "the HC mix weight is not bound");
    if (!starts_with(role(2), "hc_attn_")) return c.fail_op(nb[2], "not the attention HC site");
    if (!starts_with(role(3), "attn_norm.weight")) return c.fail_op(nb[3], "the site norm is not attn_norm");
    if (!starts_with(role(8), "attn_q_a_norm.weight")) return c.fail_op(nb[8], "not attn_q_a_norm");
    if (!starts_with(role(9), "attn_kv_a_norm.weight")) return c.fail_op(nb[9], "not attn_kv_a_norm");
    if (!starts_with(role(14), "attn_k_b.weight")) return c.fail_op(nb[14], "not the absorbed k_b");
    if (!starts_with(role(16), "attn_v_b.weight")) return c.fail_op(nb[16], "not the latent value");
    if (!starts_with(role(post), "post_attention_norm.weight")) return c.fail_op(nb[post], "not post_attention_norm");
    if (!starts_with(role(post + 1u), "hc_attn_")) return c.fail_op(nb[post + 1u], "not the attention HC site");
    if (code(3) != vm::RmsF32) return c.fail_op(nb[3], "the site norm is not RmsF32");
    if (code(8) != vm::RmsF32 || c.op(nb[8]).ptr2 != 0) return c.fail_op(nb[8], "attn_q_a_norm is not absorbed");
    if (code(9) != vm::RmsF32 || c.op(nb[9]).ptr3 != 0) return c.fail_op(nb[9], "attn_kv_a_norm is not a raw norm");
    for (const size_t i : {10u, 13u})
        if (code(i) != vm::QkNormRopeKv) return c.fail_op(nb[i], "not a QkNormRopeKv");
    if (!(c.op(nb[10]).flags & vm::SkipRms)) return c.fail_op(nb[10], "the key rope is not a SkipRms rope");
    if (code(15) != vm::PagedKvStore) return c.fail_op(nb[15], "no paged KV store");
    if (code(17) != vm::GatedNorm) return c.fail_op(nb[17], "no gated-MLA value gate");
    if (code(post) != vm::RmsF32 || code(post + 1u) != vm::HcPost)
        return c.fail_op(nb[post + 1u], "the block does not close on HcPost");
    o->hc_norm = nb[0];
    o->mix = nb[1];
    o->reduce = nb[2];
    o->site_rms = nb[3];
    o->q_a = nb[4];
    o->kv_lora = nb[5];
    o->kv_rope = nb[6];
    o->gate = nb[7];
    o->q_a_norm = nb[8];
    o->kv_a_norm = nb[9];
    o->key_rope = nb[10];
    o->q_b_nope = nb[11];
    o->q_b_rope = nb[12];
    o->q_rope = nb[13];
    o->absorb = nb[14];
    o->store = nb[15];
    o->attend = nb[16];
    o->gated = nb[17];
    o->out = nb[18];
    o->post_rms = nb[post];
    o->post_hc = nb[post + 1u];
    return true;
}

bool build_attn(Ctx& c, const AttnOps& o, std::vector<Segment>* out) {
    std::vector<Segment> segs;
    const auto seg = [&](uint32_t first, uint32_t last) -> Segment& {
        Segment sg;
        sg.op_first = first;
        sg.op_last = last;
        segs.push_back(std::move(sg));
        return segs.back();
    };
    const auto dense_kind = [&](uint32_t i) {
        return c.op(i).opcode == vm::GemvQ8Dp4a ? StepKind::Gemv : StepKind::GemvW;
    };
    { // HC pre + the site norm -> Q8
        Step st;
        const uint32_t ops[4] = {o.hc_norm, o.mix, o.reduce, o.site_rms};
        if (!make_hc_pre(c, ops, kHcMla, &st)) return false;
        seg(o.hc_norm, o.site_rms + 1u).steps.push_back(st);
    }
    { // attention_norm -> q / kv latent / k_pe / gate, one weight load per row for all M tokens
        const uint32_t ops[4] = {o.q_a, o.kv_lora, o.kv_rope, o.gate};
        uint32_t fmt[4] = {};
        const uint32_t stage[4] = {kStageQ8, kStageQ8, kStageQ8, kStageQ8};
        if (!q8_lane_fmt(c, o.q_a, true, false, &fmt[0])) return false;
        if (!q8_lane_fmt(c, o.kv_lora, true, true, &fmt[1])) return false;
        if (!q8_lane_fmt(c, o.kv_rope, true, true, &fmt[2])) return false;
        if (!q8_lane_fmt(c, o.gate, true, false, &fmt[3])) return false;
        const StepKind kind = dense_kind(o.q_a);
        for (int i = 1; i < 4; ++i)
            if (dense_kind(ops[static_cast<size_t>(i)]) != kind)
                return c.fail("a mixed Q8 / W4 projection group has no single batch lane layout");
        Step st;
        if (!gemv_step(c, kind, ops, fmt, stage, 4u, &st)) return false;
        seg(o.q_a, o.gate + 1u).steps.push_back(st);
    }
    { // attn_q_a_norm fused into q_b_nope/q_b_rope (kStageRmsQ) + attn_kv_a_norm / rope / cache store / attn_k_b absorb
        if (c.op(o.q_a_norm).rows != 1u || c.op(o.q_a_norm).cols != 1024u)
            return c.fail_op(o.q_a_norm, "attn_q_a_norm is not a 1024-wide RMS");
        const uint32_t ops[2] = {o.q_b_nope, o.q_b_rope};
        uint32_t fmt[2] = {};
        const uint32_t stage[2] = {kStageRmsQ, kStageRmsQ};
        if (!q8_lane_fmt(c, o.q_b_nope, true, false, &fmt[0])) return false;
        if (!q8_lane_fmt(c, o.q_b_rope, true, false, &fmt[1])) return false;
        if (dense_kind(o.q_b_nope) != dense_kind(o.q_b_rope))
            return c.fail("a mixed Q8 / W4 q_b group has no single batch lane layout");
        Step g;
        if (!gemv_step(c, dense_kind(o.q_b_nope), ops, fmt, stage, 2u, &g, o.q_a_norm)) return false;
        Step a;
        if (!make_absorb(c, o.absorb, o.kv_a_norm, o.key_rope, o.store, &a)) return false;
        Segment& sg = seg(o.q_a_norm, o.q_b_rope + 1u);
        sg.steps.push_back(g);
        sg.steps.push_back(a);
    }
    { // causal MLA attention, then the gated latent value projection
        Step at;
        Step vg;
        if (!make_attend(c, o.attend, o.q_rope, o.store, &at)) return false;
        if (!make_value_gate(c, o.attend, o.gated, &vg)) return false;
        Segment& sg = seg(o.q_rope, o.gated + 1u);
        sg.steps.push_back(at);
        sg.steps.push_back(vg);
    }
    { // attn_output over the Q8 latent
        Step st;
        const uint32_t ops[1] = {o.out};
        uint32_t fmt[1] = {};
        const uint32_t stage[1] = {kStageQ8};
        if (!q8_lane_fmt(c, o.out, true, false, &fmt[0])) return false;
        if (!gemv_step(c, dense_kind(o.out), ops, fmt, stage, 1u, &st)) return false;
        seg(o.out, o.out + 1u).steps.push_back(st);
    }
    { // post_attention_norm + HcPost
        Step st;
        if (!make_hc_post(c, UINT32_MAX, o.post_rms, o.post_hc, kHcMla, &st)) return false;
        seg(o.post_rms, o.post_hc + 1u).steps.push_back(st);
    }
    out->insert(out->end(), segs.begin(), segs.end());
    return true;
}

constexpr uint32_t kNoOp = UINT32_MAX;

// One Hy4 latent-MoE FFN site, as core/vm_lower_hy4.cpp lowers it (GridBarriers dropped), across every launch it
// spans (Ffn | FfnIq, then MoeIq / Aux for VEGAJET_FUSE_MOE_IQ_GU*, then the closing Ffn):
//   HcNorm, mix, HcReduce, ffn_norm (fr, frq, frs)
//   ffn_gate_inp (lg), ffn_routed_down (u) [, ffn_gate_shexp (xg), ffn_up_shexp (xu)]
//   MoeRouterTopK [, ActMulQ8 (xq, xs), ffn_down_shexp (sd)]
//   ffn_gate_exps, ffn_up_exps, ActMulF32, ffn_down_exps, MoeExpertCombine (lm)
//   ArTile x 0..2 (TP), QuantizeF32 (lmq, lms), ffn_routed_up (mu | fo) [, ResidualAddF32 (fo = mu + sd)]
//   post_ffw_norm, HcPost
// pass-31c only knew the shexp-free order (TopK right after ffn_routed_down), so all 41 MoE layers of the shared-
// expert Hy4-Flash failed at op 6 ("no MoeRouterTopK") and the whole FFN ran per token (dispatches = 1629).
struct FfnOps {
    uint32_t hc_norm = 0, mix = 0, reduce = 0, site_rms = 0;
    uint32_t router = 0, routed_down = 0;
    uint32_t sh_gate = kNoOp, sh_up = kNoOp, sh_act = kNoOp, sh_down = kNoOp;
    uint32_t topk = 0;
    uint32_t ex_gate = 0, ex_up = 0, ex_act = 0, ex_down = 0, combine = 0;
    uint32_t quant = 0, routed_up = 0, res_add = kNoOp, post_rms = 0, post_hc = 0;
    uint32_t n_ar = 0;
    bool shexp() const { return sh_gate != kNoOp; }
};

bool is_dense_gemv(uint32_t opc) { return opc == vm::GemvQ8Dp4a || opc == vm::GemvQ4Dot8 || opc == vm::GemvQ4A8; }

bool match_ffn(Ctx& c, const std::vector<uint32_t>& nb, FfnOps* o) {
    if (nb.size() < 15u) return c.fail("the FFN site has " + std::to_string(nb.size()) + " ops");
    const auto code = [&](size_t i) { return c.op(nb[i]).opcode; };
    const auto role = [&](size_t i) { return c.role(nb[i]); };
    const auto bad = [&](size_t i, const char* why) { return c.fail_op(nb[std::min(i, nb.size() - 1u)], why); };
    const auto is = [&](size_t i, uint32_t opc, const char* role_prefix) {
        return i < nb.size() && code(i) == opc && (!role_prefix || starts_with(role(i), role_prefix));
    };
    const auto dense = [&](size_t i, const char* role_prefix) {
        return i < nb.size() && is_dense_gemv(code(i)) && !(c.op(nb[i]).flags & vm::ExpertIndexed) &&
               starts_with(role(i), role_prefix);
    };
    if (code(0) != vm::HcNorm) return bad(0, "the FFN site does not open with HcNorm");
    if (!starts_with(role(1), "hc_ffn_fn.weight")) return bad(1, "the FFN HC mix is not bound");
    if (!starts_with(role(2), "hc_ffn_")) return bad(2, "not the FFN HC site");
    if (code(3) != vm::RmsF32 || !starts_with(role(3), "ffn_norm.weight") || c.op(nb[3]).ptr2 == 0)
        return bad(3, "the FFN site norm loses its f32 image");
    if (!is(4, vm::GemvF32, "ffn_gate_inp.weight")) return bad(4, "the router logits are not ffn_gate_inp");
    if (!is(5, vm::GemvQ8Dp4a, "ffn_routed_down.weight")) return bad(5, "the latent projection is not ffn_routed_down");
    size_t p = 6;
    if (dense(p, "ffn_gate_shexp.weight")) { // shared expert, phase 1: gate / up next to the router
        o->sh_gate = nb[p++];
        if (!dense(p, "ffn_up_shexp.weight")) return bad(p, "ffn_gate_shexp without ffn_up_shexp");
        o->sh_up = nb[p++];
    }
    if (!is(p, vm::MoeRouterTopK, nullptr)) return bad(p, "no MoeRouterTopK");
    o->topk = nb[p++];
    if (o->shexp()) { // shared expert, phases 2 / 3: SwiGLU -> Q8 beside the top-k, then ffn_down_shexp
        if (!is(p, vm::ActMulQ8, nullptr)) return bad(p, "no shared-expert ActMulQ8");
        o->sh_act = nb[p++];
        if (!dense(p, "ffn_down_shexp.weight")) return bad(p, "no ffn_down_shexp");
        o->sh_down = nb[p++];
    }
    if (!is(p, vm::GemvIqPacked, "ffn_gate_exps.weight")) return bad(p, "the routed gate experts are not IQ packed");
    o->ex_gate = nb[p++];
    if (!is(p, vm::GemvIqPacked, "ffn_up_exps.weight")) return bad(p, "the routed up experts are not IQ packed");
    o->ex_up = nb[p++];
    if (!is(p, vm::ActMulF32, nullptr)) return bad(p, "no clamped SwiGLU");
    o->ex_act = nb[p++];
    if (!is(p, vm::GemvIqPacked, "ffn_down_exps.weight")) return bad(p, "the routed down experts are not IQ packed");
    o->ex_down = nb[p++];
    if (!is(p, vm::MoeExpertCombine, nullptr)) return bad(p, "no expert combine");
    o->combine = nb[p++];
    while (is(p, vm::ArTile, nullptr)) { // the cross-rank sums (lm [, sd]) stay batched collectives, not plan steps
        ++o->n_ar;
        ++p;
    }
    if (!is(p, vm::QuantizeF32, nullptr)) return bad(p, "no f32 quantize");
    o->quant = nb[p++];
    if (!is(p, vm::GemvQ8Dp4a, "ffn_routed_up.weight")) return bad(p, "the output projection is not ffn_routed_up");
    o->routed_up = nb[p++];
    if (o->shexp()) {
        if (!is(p, vm::ResidualAddF32, nullptr)) return bad(p, "the shared expert is not added to ffn_routed_up");
        o->res_add = nb[p++];
    }
    if (!is(p, vm::RmsF32, "post_ffw_norm.weight")) return bad(p, "not post_ffw_norm");
    o->post_rms = nb[p++];
    if (!is(p, vm::HcPost, "hc_ffn_")) return bad(p, "the block does not close on the FFN HcPost");
    o->post_hc = nb[p++];
    if (p != nb.size()) return bad(p, "trailing ops after the FFN block");
    o->hc_norm = nb[0];
    o->mix = nb[1];
    o->reduce = nb[2];
    o->site_rms = nb[3];
    o->router = nb[4];
    o->routed_down = nb[5];
    return true;
}

// vj_hy4b_gemv's act_stage (kStageSwiglu) reproduces a plain-SiLU 512-wide ActMulQ8 only. Checked up front so a
// shared expert outside that shape keeps its hybrid ops instead of failing the whole layer.
bool swiglu_fusable(Ctx& c, uint32_t act_op, uint32_t gemv_op) {
    const vm::VjVmOpDesc& a = c.op(act_op);
    const vm::VjVmOpDesc& g = c.op(gemv_op);
    return a.opcode == vm::ActMulQ8 && !(a.flags & (vm::SwigluClamp | vm::GeGluActivation | vm::Sub4Activation)) &&
           a.cols == 512u && a.rows <= 1u && g.cols == 512u && g.ptr2 == a.ptr2 && g.ptr3 == a.ptr3 &&
           !(g.flags & (vm::ExpertIndexed | vm::Sub4Activation));
}

bool build_ffn(Ctx& c, const FfnOps& o, std::vector<Segment>* out) {
    std::vector<Segment> segs;
    // [first, last) split at launch boundaries (no segment may straddle a launch); the steps go to the first piece,
    // the other pieces only retire their ops (a MoeIq / Aux launch the batch MoE kernel replaces as a whole).
    const auto seg = [&](uint32_t first, uint32_t last, std::vector<Step> steps) {
        bool lead = true;
        for (uint32_t a = first; a < last;) {
            uint32_t b = a + 1u;
            while (b < last && c.op_launch[b] == c.op_launch[a]) ++b;
            Segment sg;
            sg.op_first = a;
            sg.op_last = b;
            if (lead) sg.steps = steps;
            lead = false;
            segs.push_back(std::move(sg));
            a = b;
        }
    };
    const auto dense_kind = [&](uint32_t i) {
        return c.op(i).opcode == vm::GemvQ8Dp4a ? StepKind::Gemv : StepKind::GemvW;
    };
    const vm::VjVmOpDesc& fr = c.op(o.site_rms);
    { // HC pre + the FFN site norm (f32 image kept for the router)
        Step st;
        const uint32_t ops[4] = {o.hc_norm, o.mix, o.reduce, o.site_rms};
        if (!make_hc_pre(c, ops, kHcFfn, &st)) return false;
        seg(o.hc_norm, o.site_rms + 1u, {st});
    }
    { // router logits (BF16 / F32 rows, one wave per row) + routed_down [+ the shared expert's gate / up]
        if (c.op(o.router).ptr1 != fr.ptr2) return c.fail_op(o.router, "the router does not read ffn_norm's f32 image");
        std::vector<Step> steps;
        Step rs;
        const uint32_t rops[1] = {o.router};
        const uint32_t rfmt[1] = {static_cast<uint32_t>((c.op(o.router).flags & vm::Bf16Weights) ? kBf16 : kF32)};
        const uint32_t rstage[1] = {kStageF32};
        if (!gemv_step(c, StepKind::Router, rops, rfmt, rstage, 1u, &rs)) return false;
        steps.push_back(rs);
        std::vector<uint32_t> group = {o.routed_down};
        if (o.shexp()) {
            group.push_back(o.sh_gate);
            group.push_back(o.sh_up);
        }
        // one weight-streaming launch per lane layout; every member reads the site's Q8 image
        for (const StepKind kind : {StepKind::Gemv, StepKind::GemvW}) {
            uint32_t ops[3] = {}, fmt[3] = {}, stage[3] = {};
            uint32_t n = 0;
            for (const uint32_t g : group) {
                if (dense_kind(g) != kind) continue;
                if (c.op(g).ptr2 != fr.ptr3 || c.op(g).ptr3 != fr.ptr4)
                    return c.fail_op(g, "an FFN projection does not read ffn_norm's Q8 image");
                if (!q8_lane_fmt(c, g, false, false, &fmt[n])) return false;
                stage[n] = kStageQ8;
                ops[n++] = g;
            }
            if (n == 0) continue;
            Step st;
            if (!gemv_step(c, kind, ops, fmt, stage, n, &st)) return false;
            steps.push_back(st);
        }
        seg(o.router, (o.shexp() ? o.sh_up : o.routed_down) + 1u, steps);
    }
    { // the top-k is re-derived inside the MoE kernel; the shared expert's SwiGLU is fused into ffn_down_shexp
        if (o.shexp() && swiglu_fusable(c, o.sh_act, o.sh_down)) {
            Step st;
            const uint32_t ops[1] = {o.sh_down};
            uint32_t fmt[1] = {};
            const uint32_t stage[1] = {kStageSwiglu};
            if (!q8_lane_fmt(c, o.sh_down, false, false, &fmt[0])) return false;
            if (!gemv_step(c, dense_kind(o.sh_down), ops, fmt, stage, 1u, &st, o.sh_act)) return false;
            seg(o.topk, o.sh_down + 1u, {st});
        } else {
            seg(o.topk, o.topk + 1u, {}); // the shared expert (if any) keeps its hybrid ActMulQ8 + batched GEMM
        }
    }
    { // the batch MoE kernel re-derives selection, weights and combine from the logits it is handed
        Step st;
        if (!make_moe(c, o.router, o.topk, o.ex_gate, o.ex_up, o.ex_act, o.ex_down, o.combine, &st)) return false;
        seg(o.ex_gate, o.ex_down + 1u, {st});
    }
    seg(o.combine, o.combine + 1u, {}); // the combine runs inside the MoE launch
    { // routed_up fused with the f32 -> Q8 quantize (after the batched ArTile sums lm across ranks)
        if (c.op(o.quant).ptr0 != c.op(o.combine).ptr3)
            return c.fail_op(o.quant, "the quantize does not read the (all-reduced) combine output");
        Step st;
        const uint32_t ops[1] = {o.routed_up};
        uint32_t fmt[1] = {};
        const uint32_t stage[1] = {kStageQuant};
        if (!q8_lane_fmt(c, o.routed_up, false, false, &fmt[0])) return false;
        if (!gemv_step(c, StepKind::Gemv, ops, fmt, stage, 1u, &st, o.quant)) return false;
        seg(o.quant, o.routed_up + 1u, {st});
    }
    { // [mu + sd] + post_ffw_norm + HcPost
        Step st;
        if (o.shexp()) {
            const vm::VjVmOpDesc& ad = c.op(o.res_add);
            if (ad.ptr0 != c.op(o.routed_up).ptr4 || ad.ptr1 != c.op(o.sh_down).ptr4)
                return c.fail_op(o.res_add, "the residual add is not ffn_routed_up + ffn_down_shexp");
            if (!make_hc_post(c, o.res_add, o.post_rms, o.post_hc, kHcFfn, &st)) return false;
            seg(o.res_add, o.post_hc + 1u, {st});
        } else { // no addend: the plain post (post_ffn would read a null sd)
            if (!make_hc_post(c, kNoOp, o.post_rms, o.post_hc, kHcMla, &st)) return false;
            seg(o.post_rms, o.post_hc + 1u, {st});
        }
    }
    out->insert(out->end(), segs.begin(), segs.end());
    return true;
}

// ---- one launch for two adjacent HC halves ------------------------------------------------------------------
// vj_hy4b_hc already runs a post half and a pre half in ONE dispatch: grid = [P: M][A: 96 | 192][B: M], chained by
// the kernel's own P -> A -> B counters. The recognizers emit the two halves as two steps, so every layer pays two
// launches (and two full pipeline drains) for one launch's worth of work. Hy4-Flash has two adjacencies where the
// halves touch with nothing but grid barriers between them:
//     attention post_attention_norm + HcPost(L)  ->  FFN HcNorm + mix + HcReduce + ffn_norm(L)
//     FFN post_ffw_norm + HcPost(L)              ->  attention HcNorm + mix + HcReduce + attn_norm(L + 1)
// Folding each pair removes one dispatch and one global barrier, and changes nothing else: the merged launch runs
// the same P, A and B workgroups over the same buffers, with the same sync block and the same partials, in the same
// order. It refuses (keeps two launches) unless the post half is a bare post, the pre half a bare pre, every op
// between the two segments is a GridBarrier, and the pre half's HcNorm reads exactly the stream the post half wrote
// (same token-0 address, same per-token stride), so an Engram injection or a different HC buffer can never be
// silently swallowed.
// VJ_HY4_HC_MERGE=0 keeps the halves as two launches: the one-variable A/B for the merge, and the escape hatch if a
// first live run ever reports a vj_hy4b_hc timeout (the kernel's own bounded waits turn a broken chain into a status
// bit, never a hang, but two launches are the shape the 623-launch run was validated with).
bool hc_merge_enabled() {
    const char* v = std::getenv("VJ_HY4_HC_MERGE");
    return !(v && v[0] != '\0' && std::strcmp(v, "0") == 0);
}
bool merge_hc_halves(Ctx& c, std::vector<Segment>* segs) {
    if (!hc_merge_enabled()) return true;
    const auto bare = [](const Segment& sg, bool want_post) {
        return sg.steps.size() == 1u && sg.steps[0].kind == StepKind::Hc &&
               (want_post ? (sg.steps[0].hc_post != 0 && sg.steps[0].hc_pre == 0)
                          : (sg.steps[0].hc_pre != 0 && sg.steps[0].hc_post == 0));
    };
    for (size_t i = 0; i + 1u < segs->size();) {
        Segment& a = (*segs)[i];
        Segment& b = (*segs)[i + 1u];
        bool ok = bare(a, true) && bare(b, false) && a.op_last <= b.op_first;
        for (uint32_t q = a.op_last; ok && q < b.op_first; ++q) ok = c.op(q).opcode == vm::GridBarrier;
        if (!ok) { ++i; continue; }
        const size_t ao = size_t(a.steps[0].desc_va - c.base_va), bo = size_t(b.steps[0].desc_va - c.base_va);
        if (ao + sizeof(HcDesc) > c.img.size() || bo + sizeof(HcDesc) > c.img.size()) { ++i; continue; }
        HcDesc ha, hb;
        std::memcpy(&ha, c.img.data() + ao, sizeof ha);
        std::memcpy(&hb, c.img.data() + bo, sizeof hb);
        if (ha.pre.variant != kHcNone || hb.post.variant != kHcNone || ha.post.hc != hb.pre.hc ||
            ha.post.hc_st != hb.pre.hc_st) { ++i; continue; }
        ha.pre = hb.pre; // one descriptor: the kernel's P/A/B chain already spans both halves
        std::memcpy(c.img.data() + ao, &ha, sizeof ha);
        a.steps[0].hc_pre = b.steps[0].hc_pre;
        a.steps[0].grid_x = b.steps[0].grid_x; // the pre half's mix workgroup count
        a.op_last = b.op_last;
        segs->erase(segs->begin() + static_cast<std::ptrdiff_t>(i + 1u));
        ++c.merged_hc;
        ++i;
    }
    return true;
}

// The whole per-rank plan, built twice: the first pass sizes the descriptor arena, the second one fills it once the
// device VA is known (descriptors embed absolute pointers, including their own sync counters).
bool build_plan(Ctx& c, std::vector<Segment>* segs, uint32_t* layers) {
    std::vector<Segment> out;
    uint32_t layer_count = 0;
    std::string first_error;
    for (int32_t L = 0; L < static_cast<int32_t>(c.plan->n_layers); ++L) {
        std::vector<uint32_t> attn_launch, ffn_launch;
        for (size_t li = 0; li < c.plan->launches.size(); ++li) {
            if (c.plan->launches[li].layer != L) continue;
            const vmplan::Kernel k = c.plan->launches[li].kernel;
            if (k == vmplan::Kernel::Mla) {
                attn_launch.push_back(static_cast<uint32_t>(li));
            } else if (k == vmplan::Kernel::Ffn || k == vmplan::Kernel::FfnIq || k == vmplan::Kernel::MoeIq ||
                       k == vmplan::Kernel::Aux) { // Aux: the unfused expert SwiGLU between MoeIq launches
                ffn_launch.push_back(static_cast<uint32_t>(li));
            }
        }
        bool any = false;
        for (const uint32_t li : attn_launch) {
            std::vector<uint32_t> nb;
            for (uint32_t k = 0; k < c.launch_ops[li]; ++k) {
                const uint32_t i = c.launch_first[li] + k;
                if (c.op(i).opcode != vm::GridBarrier) nb.push_back(i);
            }
            if (nb.empty() || c.op(nb[0]).opcode != vm::HcNorm) continue;
            AttnOps o;
            c.err.clear();
            if (match_attn(c, nb, &o) && build_attn(c, o, &out)) {
                any = true;
            } else if (first_error.empty()) {
                first_error = "layer " + std::to_string(L) + " attention: " + c.err;
            }
        }
        if (!ffn_launch.empty()) { // the site may span several launches; no segment may straddle one
            std::vector<uint32_t> nb;
            bool contiguous = true;
            for (size_t i = 0; i < ffn_launch.size(); ++i) {
                if (i && ffn_launch[i] != ffn_launch[i - 1] + 1u) contiguous = false;
                for (uint32_t k = 0; k < c.launch_ops[ffn_launch[i]]; ++k) {
                    const uint32_t idx = c.launch_first[ffn_launch[i]] + k;
                    if (c.op(idx).opcode != vm::GridBarrier) nb.push_back(idx);
                }
            }
            FfnOps o;
            c.err.clear();
            if (!contiguous) {
                if (first_error.empty()) first_error = "layer " + std::to_string(L) + " FFN: launches not contiguous";
            } else if (!match_ffn(c, nb, &o)) {
                if (first_error.empty()) first_error = "layer " + std::to_string(L) + " FFN: " + c.err;
            } else {
                const size_t before = out.size();
                std::vector<Segment> local;
                if (!build_ffn(c, o, &local)) {
                    out.resize(before);
                    if (first_error.empty()) first_error = "layer " + std::to_string(L) + " FFN: " + c.err;
                } else {
                    bool ok = true;
                    for (const auto& sg : local)
                        if (c.op_launch[sg.op_first] != c.op_launch[sg.op_last - 1u]) ok = false;
                    if (!ok) {
                        out.resize(before);
                        if (first_error.empty())
                            first_error = "layer " + std::to_string(L) + " FFN: a segment straddles two launches";
                    } else {
                        out.insert(out.end(), local.begin(), local.end());
                        any = true;
                    }
                }
            }
        }
        layer_count += any ? 1u : 0u;
    }
    std::sort(out.begin(), out.end(), [](const Segment& a, const Segment& b) { return a.op_first < b.op_first; });
    for (size_t i = 1; i < out.size(); ++i)
        if (out[i].op_first < out[i - 1].op_last) return c.fail("overlapping segments");
    if (!merge_hc_halves(c, &out)) return false;
    *segs = std::move(out);
    *layers = layer_count;
    if (c.err.empty() && !first_error.empty()) c.err = first_error;
    return true;
}

} // namespace

bool VmEngine::hy4_fast_setup(RankState& s, uint32_t rank, std::string* why) {
    s.hy4_fast.clear();
    if (!hy4f::enabled() || !s.hy4_hybrid || !s.batch_values || s.batch_M < 2u || !s.values || s.prog_host.empty() ||
        plan_.launches.empty())
        return true;
    if (s.op_spans.size() != s.prog_host.size()) return true; // no dataflow index: keep the hybrid path

    Ctx c;
    c.s = &s;
    c.plan = &plan_;
    c.batch_M = s.batch_M;
    c.launch_first.assign(plan_.launches.size(), 0);
    c.launch_ops.assign(plan_.launches.size(), 0);
    c.op_launch.assign(s.prog_host.size(), 0);
    for (size_t li = 0, acc = 0; li < plan_.launches.size(); ++li) {
        c.launch_first[li] = static_cast<uint32_t>(acc);
        c.launch_ops[li] = static_cast<uint32_t>(plan_.launches[li].ops.size());
        for (size_t k = 0; k < plan_.launches[li].ops.size(); ++k)
            if (acc + k < s.op_launch.size()) c.op_launch[acc + k] = static_cast<uint32_t>(li);
        acc += plan_.launches[li].ops.size();
    }
    if (c.op_launch.size() != s.prog_host.size()) return true; // the plan and the program disagree

    // Pass 1: size the arena on a throwaway image (the recognizers are deterministic).
    std::vector<Segment> probe_segs;
    uint32_t probe_layers = 0;
    c.img.assign(size_t(1) << 16, 0); // any non-empty backing store; alloc() grows it
    c.base_va = 0;
    c.off = 0;
    c.sync_regions.clear();
    if (!build_plan(c, &probe_segs, &probe_layers) || probe_segs.empty()) {
        if (!c.err.empty())
            std::fprintf(stderr, "[vegajet] VJ_HY4_FAST_BATCH rank %u: nothing matched (%s); hybrid batch kept\n",
                         rank, c.err.c_str());
        else
            std::fprintf(stderr, "[vegajet] VJ_HY4_FAST_BATCH rank %u: nothing matched; hybrid batch kept\n", rank);
        return true;
    }
    const uint32_t bytes = (c.off + 255u) / 256u * 256u;

    // Pass 2: the real arena VA, so every descriptor embeds its final pointers.
    kfd::KfdArena& arena = be_->arena(rank);
    const uint64_t arena_va = arena.alloc(bytes, 256u, kfd::Tier::HOT);
    if (!arena_va) {
        std::fprintf(stderr, "[vegajet] VJ_HY4_FAST_BATCH rank %u: no room for %.1f KiB of descriptors\n", rank,
                     double(bytes) / 1024.0);
        return true;
    }
    c.img.assign(size_t(1) << 16, 0);
    c.base_va = arena_va;
    c.off = 0;
    c.sync_regions.clear();
    std::vector<Segment> segs;
    uint32_t layers = 0;
    c.err.clear();
    c.merged_hc = 0; // counted on the real pass only
    if (!build_plan(c, &segs, &layers) || segs.empty() || c.off > bytes) {
        std::fprintf(stderr, "[vegajet] VJ_HY4_FAST_BATCH rank %u: the descriptor pass disagreed with its probe; "
                             "hybrid batch kept\n",
                     rank);
        return true;
    }

    hy4f::Plan plan;
    plan.moe_wgs = hy4f::moe_wgs_from_env();
    for (size_t i = 0; i < hy4f::kStepKinds; ++i) {
        const hy4f::StepKind k = static_cast<hy4f::StepKind>(i);
        uint64_t obj = 0;
        std::string kw;
        if (be_->kernel(rank, hy4f::kernel_symbol(k), &obj, &kw) && obj) plan.set_kernel(k, obj);
    }
    for (auto& sg : segs)
        for (auto& st : sg.steps)
            if (st.kind == hy4f::StepKind::MoeIq) st.grid_x = plan.moe_wgs;
    plan.segments() = std::move(segs);
    plan.arena_va = arena_va;
    plan.arena_bytes = bytes;
    plan.sync_regions = c.sync_regions;
    if (!plan.kernels_ready()) {
        std::fprintf(stderr, "[vegajet] VJ_HY4_FAST_BATCH rank %u: a matched segment needs a kernel the loaded code "
                             "objects do not export; hybrid batch kept\n",
                     rank);
        return true;
    }

    c.img.resize(size_t(c.off), 0);
    std::string uw;
    if (!be_->upload(rank, arena_va, c.img.data(), c.img.size(), &uw)) {
        std::fprintf(stderr, "[vegajet] VJ_HY4_FAST_BATCH rank %u: descriptor upload failed (%s); hybrid batch kept\n",
                     rank, uw.c_str());
        return true;
    }

    size_t steps = 0, ops = 0, worst = 0;
    for (const auto& sg : plan.segments()) {
        steps += sg.steps.size();
        ops += sg.op_last - sg.op_first;
        worst = std::max<size_t>(worst, sg.op_last - sg.op_first);
    }
    std::fprintf(stderr,
                 "[vegajet] VJ_HY4_FAST_BATCH: rank %u: %zu launches replace %zu ops over %u of %u layer(s) "
                 "(largest span %zu ops, M = 2..%u, MoE %u WGs, %u HC half-merge(s), %.1f KiB of descriptors)\n",
                 rank, steps, ops, layers, plan_.n_layers, worst, hy4f::kMaxM, plan.moe_wgs, c.merged_hc,
                 double(plan.arena_bytes) / 1024.0);
    s.hy4_fast = std::move(plan);
    (void)why;
    return true;
}

BatchDispatch VmEngine::hy4_fast_dispatch(const RankState& s, const hy4f::Step& st, uint32_t M, uint32_t pos0) const {
    BatchDispatch d{};
    d.barrier = true; // every step waits for the previous dispatch of the chunk
    d.kernel_object = s.hy4_fast.kernel(st.kind);
    d.wg_x = hy4f::step_threads(st.kind);
    d.wg_y = 1;
    d.wg_z = 1;
    d.grid_x = hy4f::step_grid(st, M) * d.wg_x;
    d.grid_y = 1;
    d.grid_z = 1;
    const hy4f::Args args{st.desc_va, M, pos0, s.io + offsetof(IoBlock, status)};
    std::memcpy(d.kernarg, &args, sizeof args);
    d.kernarg_bytes = hy4f::kKernargBytes;
    return d;
}

} // namespace vegajet::vmengine
