// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_kfd_backend.hpp"
#include "core/ds41_iq1m_hc_carry.hpp"
#include "core/ds41_iq1m_query.hpp"
#include "ops/kernels/vj_ds41_iq1m_dense_abi.hpp"
#include "ops/kernels/vj_ds41_iq1m_radix.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#ifdef __linux__
#include <linux/kfd_ioctl.h>
#endif
#include <cstring>

#include "ops/kernels/vj_ds41_hc_pre_v2.hpp"

namespace vegajet::ds41_iq1m {
namespace {

bool set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

DispatchGrid shared_gu_grid(ds41_iq1m_dense_abi::DenseQ5kGuF32Args& gu) {
    const auto* env=std::getenv("VJ_IQ_FULL_GU");
    const bool full=gu.cols==5120 && env && !std::strcmp(env,"1");
    gu.pad0=full ? 4 : 0;
    return make_workitem_grid(full ? (gu.rows+3u)>>2 : (gu.rows+7u)>>3,gu.m_tokens);
}

bool wide_router(bool striped) {
    const auto* env=std::getenv("VJ_IQ_BF64");
    return !striped && env && !std::strcmp(env,"1");
}

// Null tags are the existing group-start stamps. Expose the intervals
// IqMri::save deliberately omits, separately from the kernel TSV. These
// are *not* idle times: they include untagged work, peers and CPU waits.
void report_gaps(const IqMri& trace,const uint64_t* ticks,unsigned pos,FILE* log) {
    for (unsigned j=1;j+1<trace.n;++j) {
        if (trace.tags[j].name) continue;
        const auto& prev=trace.tags[j-1];
        const auto& next=trace.tags[j+1];
        std::fprintf(log,"MEASURED gap0 pos=%u layer=%u from=%s to=%s ticks=%llu us=%.2f\n",
                     pos,trace.tags[j].layer,prev.name?prev.name:"start",next.name?next.name:"start",
                     static_cast<unsigned long long>(ticks[j]-ticks[j-1]),
                     ds41tagmri::ticks_to_us(ticks[j]-ticks[j-1]));
    }
}

uint64_t bump(uint64_t& cur, uint64_t bytes) {
    cur = align_up(cur, 256ull);
    const uint64_t out = cur;
    cur += bytes;
    return out;
}

} // namespace

KfdTp3Backend::KfdTp3Backend(kfd::Device& dev, ram::Registered* cold_arena)
    : dev_(dev), cold_arena_(cold_arena) {}

KfdTp3Backend::~KfdTp3Backend() { shutdown(); }

void KfdTp3Backend::shutdown() {
    tracing_=false;
    for (auto& p:profiles_) {
        if (p.buf.handle) dev_.release_buffer(p.buf);
        p.buf={}; p.clock=nullptr; p.trace.n=0;
    }
    if (mail_.handle) dev_.release_buffer(mail_);
    if (streams_.handle) dev_.release_buffer(streams_);
    if (mirror_.handle) dev_.release_buffer(mirror_);
    if (mirror_mail_.handle) dev_.release_buffer(mirror_mail_);
    mirror_mail_={}; mirror_={}; mirror_state_={}; replica_source_={}; stripe_=balance_=false;
    mail_=streams_={}; flow_={}; ready_mask_=0; resident_carry_=prepare_=false;
    if (host_stage_.handle) dev_.release_buffer(host_stage_);
    host_stage_ = kfd::KfdBuffer{};
    for (uint32_t r = 0; r < kTpWorld; ++r) {
        if (scratch_[r].buf.handle) dev_.release_buffer(scratch_[r].buf);
        scratch_[r] = RankScratch{};
        hstage_[r] = HostStageRank{};
    }
    for (auto& b : owned_vram_) {
        if (b.handle) dev_.release_buffer(b);
    }
    owned_vram_.clear();
    index_mode_=hc_mode_=mode_=CsaMode::host;
    index_={}; scores_=0; radix_=false;
    rings_={}; kv_={}; kv_cursor_=0; chained_=joined_=inputs_=false; hc_activation_=0;
    reuse_stage_=split_csa_=false; hc_stage_={};
    initialized_ = false;
}

bool KfdTp3Backend::init(const std::string& hsaco_dir, uint32_t hidden, std::string* err) {
    shutdown();
    if (dev_.num_gpus() < kTpWorld)
        return set_err(err, "KfdTp3Backend requires 3 GPUs, found " + std::to_string(dev_.num_gpus()));
    hidden_ = hidden;

    static const char* const kModules[] = {
        "vj_kfd_base.hsaco",  // kfd_memcpy_u32: upload_to_vram and download_from_vram fail without it
        "vj_ds41_iq1m_act_quant.hsaco",
        "vj_ds41_iq1m_dense.hsaco",
        "vj_ds41_iq1m_dense_f32.hsaco",
        "vj_ds41_iq1m_gu_m1_iq1s.hsaco",       "vj_ds41_iq1m_down_m1_iq1s.hsaco",
        "vj_ds41_iq1m_gu_m1_iq1m.hsaco",       "vj_ds41_iq1m_down_m1_iq1m.hsaco",
        "vj_ds41_iq1m_gu_m1_iq2xxs.hsaco",     "vj_ds41_iq1m_down_m1_iq2xxs.hsaco",
        "vj_ds41_iq1m_gu_m1_iq2xs.hsaco",      "vj_ds41_iq1m_down_m1_iq2xs.hsaco",
        "vj_ds41_iq1m_gu_m1_iq2s.hsaco",       "vj_ds41_iq1m_down_m1_iq2s.hsaco",
        "vj_ds41_iq1m_gu_m1_f32_iq1s.hsaco",   "vj_ds41_iq1m_down_m1_f32_iq1s.hsaco",
        "vj_ds41_iq1m_gu_m1_f32_iq1m.hsaco",   "vj_ds41_iq1m_down_m1_f32_iq1m.hsaco",
        "vj_ds41_iq1m_gu_m1_f32_iq2xxs.hsaco", "vj_ds41_iq1m_down_m1_f32_iq2xxs.hsaco",
        "vj_ds41_iq1m_gu_m1_f32_iq2xs.hsaco",  "vj_ds41_iq1m_down_m1_f32_iq2xs.hsaco",
        "vj_ds41_iq1m_gu_m1_f32_iq2s.hsaco",   "vj_ds41_iq1m_down_m1_f32_iq2s.hsaco",
        "vj_ds41_iq1m_gu_batch_iq1s.hsaco",    "vj_ds41_iq1m_down_batch_iq1s.hsaco",
        "vj_ds41_iq1m_gu_batch_iq1m.hsaco",    "vj_ds41_iq1m_down_batch_iq1m.hsaco",
        "vj_ds41_iq1m_gu_batch_iq2xxs.hsaco",  "vj_ds41_iq1m_down_batch_iq2xxs.hsaco",
        "vj_ds41_iq1m_gu_batch_iq2xs.hsaco",   "vj_ds41_iq1m_down_batch_iq2xs.hsaco",
        "vj_ds41_iq1m_gu_batch_iq2s.hsaco",    "vj_ds41_iq1m_down_batch_iq2s.hsaco",
    };
    for (const char* mod : kModules) {
        const std::string path = hsaco_dir + "/" + mod;
        for (uint32_t r = 0; r < kTpWorld; ++r) {
            if (!dev_.load_hsaco(r, path, err)) return false;
        }
    }

    // Allocate one contiguous scratch BO per rank (~4 MiB/rank).
    for (uint32_t r = 0; r < kTpWorld; ++r) {
        uint64_t off = 0;
        RankScratch s{};
        const uint64_t x_f32_o = bump(off, uint64_t(6) * hidden_ * 4);
        const uint64_t x_q_o = bump(off, uint64_t(6) * hidden_);
        const uint64_t x_s_o = bump(off, uint64_t(6) * (hidden_ / 32) * 4);
        const uint64_t x_sum8_o = bump(off, uint64_t(6) * (hidden_ / 8) * 2);
        const uint64_t ea_f32_o = bump(off, uint64_t(36) * ds41_iq1m_abi::kMaxInterShard * 4);
        const uint64_t ea_q_o = bump(off, uint64_t(36) * ds41_iq1m_abi::kMaxInterShard);
        const uint64_t ea_s_o = bump(off, uint64_t(36) * (ds41_iq1m_abi::kMaxInterShard / 32) * 4);
        const uint64_t ea_sum8_o = bump(off, uint64_t(36) * (ds41_iq1m_abi::kMaxInterShard / 8) * 2);
        const uint64_t ed_f32_o = bump(off, uint64_t(36) * hidden_ * 4);
        const uint64_t y_f32_o = bump(off, uint64_t(6) * std::max<uint64_t>(hidden_, 65536) * 4);
        const uint64_t slots_o = bump(off, uint64_t(6) * sizeof(ds41_iq1m_abi::IqSlotDesc));
        const uint64_t cold_slots_o = bump(off, uint64_t(6) * sizeof(ds41_iq1m_abi::IqSlotDesc));
        const uint64_t tasks_o = bump(off, uint64_t(36) * sizeof(ds41_iq1m_abi::IqBatchTask));
        const uint64_t total = align_up(off, 4096ull);

        if (!dev_.alloc_vram(r, total, 0, s.buf, false))
            return set_err(err, "KfdTp3Backend: failed to allocate scratch VRAM on rank " + std::to_string(r));
        const uint64_t base = s.buf.va;
        s.x_f32 = base + x_f32_o;
        s.x_q = base + x_q_o;
        s.x_s = base + x_s_o;
        s.x_sum8 = base + x_sum8_o;
        s.ea_f32 = base + ea_f32_o;
        s.ea_q = base + ea_q_o;
        s.ea_s = base + ea_s_o;
        s.ea_sum8 = base + ea_sum8_o;
        s.ed_f32 = base + ed_f32_o;
        s.y_f32 = base + y_f32_o;
        s.slots_va = base + slots_o;
        s.cold_slots_va = base + cold_slots_o;
        s.tasks_va = base + tasks_o;
        scratch_[r] = s;
    }

    // Allocate one ~1 MiB host-pinned USERPTR staging buffer mapped to all 3 GPUs for zero-sync
    // async FFN + parallel TP3 dense dispatch (fits attn_o_a 3x4096 input & output.weight 43094 output).
    uint64_t hoff = 0;
    const uint64_t hx_elems = std::max<uint64_t>(hidden_, 16384ull);
    const uint64_t hy_elems = std::max<uint64_t>(hidden_, 65536ull);
    for (uint32_t r = 0; r < kTpWorld; ++r) {
        hstage_[r].x_off = bump(hoff, hx_elems * sizeof(float));
        hstage_[r].res_slots_off = bump(hoff, uint64_t(6) * sizeof(ds41_iq1m_abi::IqSlotDesc));
        hstage_[r].cold_slots_off = bump(hoff, uint64_t(6) * sizeof(ds41_iq1m_abi::IqSlotDesc));
        hstage_[r].y_off = bump(hoff, hy_elems * sizeof(float));
    }
    const uint64_t htotal = std::max<uint64_t>(align_up(hoff, 4096ull), 1024ull * 1024ull);
    if (!dev_.alloc_userptr_pinned(htotal, host_stage_, /*map_all_gpus=*/true)) {
        // Non-fatal fallback: synchronous path remains functional if userptr staging is unavailable.
        host_stage_ = kfd::KfdBuffer{};
    }

    initialized_ = true;
    return true;
}

bool KfdTp3Backend::alloc_cold_vram_slots(const uint64_t slot_bytes_per_rank[kTpWorld],
                                          uint32_t slots_per_rank,
                                          std::vector<ram::Slot>& out_slots, std::string* err) {
    out_slots.clear();
    for (uint32_t r = 0; r < kTpWorld; ++r) {
        const uint64_t stride = align_up(slot_bytes_per_rank[r], 4096ull);
        const uint64_t total = stride * slots_per_rank;
        kfd::KfdBuffer buf{};
        if (!dev_.alloc_vram(r, total, 0, buf, false))
            return set_err(err, "KfdTp3Backend: failed to allocate cold VRAM slots on rank " + std::to_string(r));
        owned_vram_.push_back(buf);
        for (uint32_t s = 0; s < slots_per_rank; ++s) {
            out_slots.push_back(ram::Slot{
                r, reinterpret_cast<void*>(buf.va + uint64_t(s) * stride), static_cast<size_t>(stride)
            });
        }
    }
    return true;
}

uint64_t KfdTp3Backend::upload_dense(uint32_t rank, const void* src, size_t bytes) {
    if (rank >= kTpWorld || !src || !bytes) return 0;
    kfd::KfdBuffer buf{};
    if (!dev_.alloc_vram(rank, align_up(bytes, 4096ull), 0, buf, false)) return 0;
    if (!dev_.upload_to_vram(rank, buf.va, src, bytes)) {
        dev_.release_buffer(buf);
        return 0;
    }
    owned_vram_.push_back(buf);
    return buf.va;
}

void* KfdTp3Backend::upload_resident_expert(uint32_t rank, const void* src, size_t bytes) {
    return reinterpret_cast<void*>(upload_dense(rank, src, bytes));
}

void* KfdTp3Backend::alloc_cold_host(size_t bytes) {
    if (!cold_arena_) return nullptr;
    return cold_arena_->take(bytes);
}

const kfd::LoadedKernel* KfdTp3Backend::kernel(uint32_t rank, const std::string& name) const {
    return dev_.get_kernel(rank, name);
}

bool KfdTp3Backend::quantize_act(uint32_t rank, uint64_t src_va, uint64_t dst_q, uint64_t dst_s, uint64_t dst_sum8,
                                 uint64_t slots_va, uint32_t k_uniform, uint32_t n_rows,
                                 uint32_t src_stride, uint32_t q_stride, uint32_t s_stride, uint32_t sum8_stride) {
    const auto* kq = kernel(rank, "vj_ds41_iq1m_act_quant");
    if (!kq || dev_.drain_requested()) return false;
    ds41_iq1m_abi::IqActQuantArgs qa{};
    qa.src_f32 = src_va;
    qa.dst_q = dst_q;
    qa.dst_s = dst_s;
    qa.dst_sum8 = dst_sum8;
    qa.slots_ptr = slots_va;
    qa.k_uniform = k_uniform;
    qa.n_rows = n_rows;
    qa.src_stride_elems = src_stride;
    qa.q_stride_bytes = q_stride;
    qa.s_stride_elems = s_stride;
    qa.sum8_stride_elems = sum8_stride;
    qa.abi = ds41_iq1m_abi::kAbiMagic;
    const DispatchGrid g = make_workitem_grid(n_rows, 1u);
    return g.valid() && dev_.enqueue_kernel(rank, *kq, g.grid_x, g.grid_y, g.grid_z, g.block_x, g.block_y, g.block_z,
                                            &qa, sizeof(qa), true);
}

bool KfdTp3Backend::run_routed_phase_m1(uint32_t rank, uint32_t gu_type, uint32_t down_type,
                                        float swiglu_clamp, const float* x_in,
                                        const ds41_iq1m_abi::IqSlotDesc* slots, uint32_t n_slots,
                                        bool add_to_out, float* y_out) {
    if (!slots || !n_slots || n_slots > 6) return false;
    const char* gu_sfx = iq_type_symbol_suffix(gu_type);
    const char* dn_sfx = iq_type_symbol_suffix(down_type);
    if (!gu_sfx || !dn_sfx) return false;
    LayerPlan lp{};
    lp.hidden = hidden_;
    lp.gate_type = lp.up_type = gu_type;
    lp.down_type = down_type;
    lp.swiglu_clamp_exp = swiglu_clamp;
    lp.gu_m1_symbol = std::string("vj_ds41_iq1m_gu_m1_") + gu_sfx;
    lp.down_m1_symbol = std::string("vj_ds41_iq1m_down_m1_") + dn_sfx;
    lp.gu_m1_f32_symbol = std::string("vj_ds41_iq1m_gu_m1_f32_") + gu_sfx;
    lp.down_m1_f32_symbol = std::string("vj_ds41_iq1m_down_m1_f32_") + dn_sfx;
    std::vector<ds41_iq1m_abi::IqSlotDesc> v(slots, slots + n_slots);
    return run_routed_m1(rank, 0u, lp, x_in, v, add_to_out, y_out);
}

bool KfdTp3Backend::run_routed_m1(uint32_t rank, uint32_t /*layer*/, const LayerPlan& lp,
                                  const float* x_in,
                                  const std::vector<ds41_iq1m_abi::IqSlotDesc>& slots,
                                  bool add_to_out, float* y_out) {
    if (!initialized_ || rank >= kTpWorld || slots.empty() || slots.size() > 6 || dev_.drain_requested())
        return false;
    const RankScratch& sc = scratch_[rank];
    uint32_t max_inter = 0;
    for (const auto& s : slots) max_inter = std::max(max_inter, s.inter);

    if (!dev_.upload_to_vram(rank, sc.x_f32, x_in, lp.hidden * sizeof(float))) return false;
    if (!dev_.upload_to_vram(rank, sc.slots_va, slots.data(), slots.size() * sizeof(ds41_iq1m_abi::IqSlotDesc)))
        return false;
    if (add_to_out && !dev_.upload_to_vram(rank, sc.y_f32, y_out, lp.hidden * sizeof(float))) return false;

    if (fp32_act_ref_) {
        const auto* k_gu = kernel(rank, lp.gu_m1_f32_symbol);
        const auto* k_dn = kernel(rank, lp.down_m1_f32_symbol);
        if (!k_gu || !k_dn) return false;

        ds41_iq1m_abi::IqGuM1F32Args gu{};
        gu.slots_ptr = sc.slots_va;
        gu.x_f32 = sc.x_f32;
        gu.ea_out = sc.ea_f32;
        gu.hidden = lp.hidden;
        gu.n_slots = static_cast<uint32_t>(slots.size());
        gu.ea_stride_elems = ds41_iq1m_abi::kMaxInterShard;
        gu.clamp = lp.swiglu_clamp_exp;
        gu.abi = ds41_iq1m_abi::kAbiMagic;
        const DispatchGrid g_gu = make_workitem_grid((max_inter + 7u) >> 3, gu.n_slots);
        if (!g_gu.valid() || !dev_.enqueue_kernel(rank, *k_gu, g_gu.grid_x, g_gu.grid_y, g_gu.grid_z,
                                                  g_gu.block_x, g_gu.block_y, g_gu.block_z, &gu, sizeof(gu), true))
            return false;

        ds41_iq1m_abi::IqDownM1F32Args dn{};
        dn.slots_ptr = sc.slots_va;
        dn.ea_f32 = sc.ea_f32;
        dn.y_out = sc.y_f32;
        dn.hidden = lp.hidden;
        dn.n_slots = gu.n_slots;
        dn.add_to_out = add_to_out ? 1u : 0u;
        dn.ea_stride_elems = ds41_iq1m_abi::kMaxInterShard;
        dn.abi = ds41_iq1m_abi::kAbiMagic;
        const DispatchGrid g_dn = make_workitem_grid((lp.hidden + 7u) >> 3, 1u);
        if (!g_dn.valid() || !dev_.enqueue_kernel(rank, *k_dn, g_dn.grid_x, g_dn.grid_y, g_dn.grid_z,
                                                  g_dn.block_x, g_dn.block_y, g_dn.block_z, &dn, sizeof(dn), true))
            return false;

        if (!dev_.submit_batch(rank) || !dev_.wait_idle(rank)) return false;
        return dev_.download_from_vram(rank, y_out, sc.y_f32, lp.hidden * sizeof(float));
    }

    const auto* k_gu = kernel(rank, lp.gu_m1_symbol);
    const auto* k_dn = kernel(rank, lp.down_m1_symbol);
    if (!k_gu || !k_dn) return false;

    // 1. Quantize x_in -> Q8_32
    if (!quantize_act(rank, sc.x_f32, sc.x_q, sc.x_s, sc.x_sum8, 0, lp.hidden, 1,
                      lp.hidden, lp.hidden, lp.hidden / 32, lp.hidden / 8))
        return false;

    // 2. Fused Gate + Up + Clamped SwiGLU across mixed-width slots
    ds41_iq1m_abi::IqGuM1Args gu{};
    gu.slots_ptr = sc.slots_va;
    gu.x_q = sc.x_q;
    gu.x_s = sc.x_s;
    gu.x_sum8 = sc.x_sum8;
    gu.ea_out = sc.ea_f32;
    gu.hidden = lp.hidden;
    gu.n_slots = static_cast<uint32_t>(slots.size());
    gu.ea_stride_elems = ds41_iq1m_abi::kMaxInterShard;
    gu.clamp = lp.swiglu_clamp_exp;
    gu.abi = ds41_iq1m_abi::kAbiMagic;
    const DispatchGrid g_gu = make_workitem_grid((max_inter + 7u) >> 3, gu.n_slots);
    if (!g_gu.valid() || !dev_.enqueue_kernel(rank, *k_gu, g_gu.grid_x, g_gu.grid_y, g_gu.grid_z,
                                              g_gu.block_x, g_gu.block_y, g_gu.block_z, &gu, sizeof(gu), true))
        return false;

    // 3. Quantize variable-inter SwiGLU outputs -> Q8_32
    if (!quantize_act(rank, sc.ea_f32, sc.ea_q, sc.ea_s, sc.ea_sum8, sc.slots_va, 0, gu.n_slots,
                      ds41_iq1m_abi::kMaxInterShard, ds41_iq1m_abi::kActQStrideInter,
                      ds41_iq1m_abi::kActSStrideInter, ds41_iq1m_abi::kActSum8StrideInter))
        return false;

    // 4. Fused Down + Weighted Combine
    ds41_iq1m_abi::IqDownM1Args dn{};
    dn.slots_ptr = sc.slots_va;
    dn.ea_q = sc.ea_q;
    dn.ea_s = sc.ea_s;
    dn.ea_sum8 = sc.ea_sum8;
    dn.y_out = sc.y_f32;
    dn.hidden = lp.hidden;
    dn.n_slots = gu.n_slots;
    dn.add_to_out = add_to_out ? 1u : 0u;
    dn.q_stride_bytes = ds41_iq1m_abi::kActQStrideInter;
    dn.s_stride_elems = ds41_iq1m_abi::kActSStrideInter;
    dn.sum8_stride_elems = ds41_iq1m_abi::kActSum8StrideInter;
    dn.abi = ds41_iq1m_abi::kAbiMagic;
    const DispatchGrid g_dn = make_workitem_grid((lp.hidden + 7u) >> 3, 1u);
    if (!g_dn.valid() || !dev_.enqueue_kernel(rank, *k_dn, g_dn.grid_x, g_dn.grid_y, g_dn.grid_z,
                                              g_dn.block_x, g_dn.block_y, g_dn.block_z, &dn, sizeof(dn), true))
        return false;

    if (!dev_.submit_batch(rank) || !dev_.wait_idle(rank)) return false;
    return dev_.download_from_vram(rank, y_out, sc.y_f32, lp.hidden * sizeof(float));
}

bool KfdTp3Backend::run_routed_batch(uint32_t rank, uint32_t /*layer*/, const LayerPlan& lp,
                                     uint32_t m_tokens, const float* x_in,
                                     const std::vector<ds41_iq1m_abi::IqBatchTask>& tasks,
                                     bool add_to_out, float* y_out) {
    if (!initialized_ || rank >= kTpWorld || !m_tokens || m_tokens > 6 || tasks.empty() || dev_.drain_requested())
        return false;
    const RankScratch& sc = scratch_[rank];
    const auto* k_gu = kernel(rank, lp.gu_batch_symbol);
    const auto* k_dn = kernel(rank, lp.down_batch_symbol);
    if (!k_gu || !k_dn) return false;

    uint32_t max_inter = 0;
    uint32_t max_slot = 0;
    for (const auto& tk : tasks) {
        max_inter = std::max(max_inter, tk.inter);
        for (uint32_t m = 0; m < tk.m_rows; ++m) max_slot = std::max(max_slot, tk.out_row[m] + 1u);
    }

    if (!dev_.upload_to_vram(rank, sc.x_f32, x_in, size_t(m_tokens) * lp.hidden * sizeof(float))) return false;
    if (!dev_.upload_to_vram(rank, sc.tasks_va, tasks.data(), tasks.size() * sizeof(ds41_iq1m_abi::IqBatchTask)))
        return false;

    // 1. Quantize M token activations
    if (!quantize_act(rank, sc.x_f32, sc.x_q, sc.x_s, sc.x_sum8, 0, lp.hidden, m_tokens,
                      lp.hidden, lp.hidden, lp.hidden / 32, lp.hidden / 8))
        return false;

    // 2. Batched GU + SwiGLU (weight reuse across m_rows in 1..6!)
    ds41_iq1m_abi::IqGuBatchArgs gu{};
    gu.tasks_ptr = sc.tasks_va;
    gu.x_q = sc.x_q;
    gu.x_s = sc.x_s;
    gu.x_sum8 = sc.x_sum8;
    gu.ea_out = sc.ea_f32;
    gu.hidden = lp.hidden;
    gu.n_tasks = static_cast<uint32_t>(tasks.size());
    gu.q_stride_bytes = lp.hidden;
    gu.s_stride_elems = lp.hidden / 32;
    gu.sum8_stride_elems = lp.hidden / 8;
    gu.ea_stride_elems = ds41_iq1m_abi::kMaxInterShard;
    gu.clamp = lp.swiglu_clamp_exp;
    gu.abi = ds41_iq1m_abi::kAbiMagic;
    const DispatchGrid g_gu = make_workitem_grid((max_inter + 7u) >> 3, gu.n_tasks);
    if (!g_gu.valid() || !dev_.enqueue_kernel(rank, *k_gu, g_gu.grid_x, g_gu.grid_y, g_gu.grid_z,
                                              g_gu.block_x, g_gu.block_y, g_gu.block_z, &gu, sizeof(gu), true))
        return false;

    // 3. Quantize all slot activations (uniform max_inter stride; each down task reads its exact inter!)
    if (!quantize_act(rank, sc.ea_f32, sc.ea_q, sc.ea_s, sc.ea_sum8, 0, max_inter, max_slot,
                      ds41_iq1m_abi::kMaxInterShard, ds41_iq1m_abi::kActQStrideInter,
                      ds41_iq1m_abi::kActSStrideInter, ds41_iq1m_abi::kActSum8StrideInter))
        return false;

    // 4. Batched Weighted Down (tasks read ea_q[out_row[m]] -> write ed_f32[out_row[m]][hidden])
    std::vector<ds41_iq1m_abi::IqBatchTask> dn_tasks = tasks;
    for (auto& tk : dn_tasks) {
        for (uint32_t m = 0; m < tk.m_rows; ++m) tk.act_row[m] = tk.out_row[m];
    }
    if (!dev_.submit_batch(rank) || !dev_.wait_idle(rank)) return false;
    if (!dev_.upload_to_vram(rank, sc.tasks_va, dn_tasks.data(), dn_tasks.size() * sizeof(ds41_iq1m_abi::IqBatchTask)))
        return false;

    ds41_iq1m_abi::IqDownBatchArgs dn{};
    dn.tasks_ptr = sc.tasks_va;
    dn.ea_q = sc.ea_q;
    dn.ea_s = sc.ea_s;
    dn.ea_sum8 = sc.ea_sum8;
    dn.ed_out = sc.ed_f32;
    dn.hidden = lp.hidden;
    dn.n_tasks = static_cast<uint32_t>(dn_tasks.size());
    dn.q_stride_bytes = ds41_iq1m_abi::kActQStrideInter;
    dn.s_stride_elems = ds41_iq1m_abi::kActSStrideInter;
    dn.sum8_stride_elems = ds41_iq1m_abi::kActSum8StrideInter;
    dn.abi = ds41_iq1m_abi::kAbiMagic;
    const DispatchGrid g_dn = make_workitem_grid((lp.hidden + 7u) >> 3, dn.n_tasks);
    if (!g_dn.valid() || !dev_.enqueue_kernel(rank, *k_dn, g_dn.grid_x, g_dn.grid_y, g_dn.grid_z,
                                              g_dn.block_x, g_dn.block_y, g_dn.block_z, &dn, sizeof(dn), true))
        return false;
    if (!dev_.submit_batch(rank) || !dev_.wait_idle(rank)) return false;

    std::vector<float> ed_host(size_t(max_slot) * lp.hidden);
    if (!dev_.download_from_vram(rank, ed_host.data(), sc.ed_f32, ed_host.size() * sizeof(float))) return false;
    if (!add_to_out) std::memset(y_out, 0, size_t(m_tokens) * lp.hidden * sizeof(float));
    for (const auto& tk : tasks) {
        for (uint32_t m = 0; m < tk.m_rows; ++m) {
            const float* src = ed_host.data() + size_t(tk.out_row[m]) * lp.hidden;
            float* dst = y_out + size_t(tk.act_row[m]) * lp.hidden;
            for (uint32_t i = 0; i < lp.hidden; ++i) dst[i] += src[i];
        }
    }
    return true;
}

bool KfdTp3Backend::run_dense_gemv(uint32_t rank, uint32_t ggml_type,
                                   uint64_t w_handle, uint32_t rows, uint32_t cols,
                                   uint32_t m_tokens, const float* x_in,
                                   bool add_to_out, float* y_out) {
    if (!initialized_ || rank >= kTpWorld || !w_handle || dev_.drain_requested()) return false;
    const RankScratch& sc = scratch_[rank];
    if (!dev_.upload_to_vram(rank, sc.x_f32, x_in, size_t(m_tokens) * cols * sizeof(float))) return false;
    if (add_to_out && !dev_.upload_to_vram(rank, sc.y_f32, y_out, size_t(m_tokens) * rows * sizeof(float)))
        return false;

    if (ggml_type == static_cast<uint32_t>(GgmlType::BF16)) {
        const auto* k = kernel(rank, "vj_ds41_iq1m_dense_bf16");
        if (!k) return false;
        ds41_iq1m_dense_abi::DenseBf16Args a{};
        a.w_ptr = w_handle;
        a.x_f32 = sc.x_f32;
        a.y_out = sc.y_f32;
        a.rows = rows;
        a.cols = cols;
        a.m_tokens = m_tokens;
        a.x_stride = cols;
        a.y_stride = rows;
        a.add_to_out = add_to_out ? 1u : 0u;
        a.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
        if (rows==384 && cols==5120 && m_tokens==1 && wide_router(stripe_)) a.pad0=64;
        const DispatchGrid g = make_workitem_grid(a.pad0==64 ? 96 : (rows+7u)>>3, m_tokens);
        if (!g.valid() || !dev_.enqueue_kernel(rank, *k, g.grid_x, g.grid_y, g.grid_z, g.block_x, g.block_y, g.block_z,
                                               &a, sizeof(a), true))
            return false;
    } else if (fp32_act_ref_) {
        const bool is_q5k = (ggml_type == static_cast<uint32_t>(GgmlType::Q5_K));
        const auto* k = kernel(rank, is_q5k ? "vj_ds41_iq1m_dense_q5k_f32" : "vj_ds41_iq1m_dense_q8_0_f32");
        if (!k) return false;
        ds41_iq1m_dense_abi::DenseF32Args a{};
        a.w_ptr = w_handle;
        a.x_f32 = sc.x_f32;
        a.y_out = sc.y_f32;
        a.rows = rows;
        a.cols = cols;
        a.m_tokens = m_tokens;
        a.n_groups = 1;
        a.x_stride = cols;
        a.y_stride = rows;
        a.add_to_out = add_to_out ? 1u : 0u;
        a.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
        const DispatchGrid g = make_workitem_grid((rows + 7u) >> 3, m_tokens);
        if (!g.valid() || !dev_.enqueue_kernel(rank, *k, g.grid_x, g.grid_y, g.grid_z, g.block_x, g.block_y, g.block_z,
                                               &a, sizeof(a), true))
            return false;
    } else {
        const bool is_q5k = (ggml_type == static_cast<uint32_t>(GgmlType::Q5_K));
        const auto* k = kernel(rank, is_q5k ? "vj_ds41_iq1m_dense_q5k" : "vj_ds41_iq1m_dense_q8_0");
        if (!k) return false;
        if (!quantize_act(rank, sc.x_f32, sc.x_q, sc.x_s, sc.x_sum8, 0, cols, m_tokens,
                          cols, cols, cols / 32, cols / 8))
            return false;
        ds41_iq1m_dense_abi::DenseQuantArgs a{};
        a.w_ptr = w_handle;
        a.x_q = sc.x_q;
        a.x_s = sc.x_s;
        a.x_sum8 = sc.x_sum8;
        a.y_out = sc.y_f32;
        a.rows = rows;
        a.cols = cols;
        a.m_tokens = m_tokens;
        a.n_groups = 1;
        a.x_q_stride = cols;
        a.x_s_stride = cols / 32;
        a.x_sum8_stride = cols / 8;
        a.y_stride = rows;
        a.add_to_out = add_to_out ? 1u : 0u;
        a.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
        const DispatchGrid g = make_workitem_grid((rows + 7u) >> 3, m_tokens);
        if (!g.valid() || !dev_.enqueue_kernel(rank, *k, g.grid_x, g.grid_y, g.grid_z, g.block_x, g.block_y, g.block_z,
                                               &a, sizeof(a), true))
            return false;
    }

    if (!dev_.submit_batch(rank) || !dev_.wait_idle(rank)) return false;
    return dev_.download_from_vram(rank, y_out, sc.y_f32, size_t(m_tokens) * rows * sizeof(float));
}

bool KfdTp3Backend::enable_index(const std::string& dir,CsaMode mode,
                                 const std::array<uint64_t,4>& planes,std::string* err,
                                 const IndexState::Replicas* peers) {
    if (!initialized_ || index_mode_!=CsaMode::host || mode==CsaMode::host || !host_stage_.host_ptr ||
        hidden_!=5120 || !dev_.load_hsaco(0,dir+"/vj_ds41_ikey_mx4.hsaco",err) ||
        !dev_.load_hsaco(0,dir+"/vj_ds41_iq1m_index.hsaco",err) ||
        !kernel(0,"vj_ds41_idx_score_mx4") || !kernel(0,"vj_ds41_idx_select")) return false;
    for (unsigned i=0;i<4;i++) {
        if (!planes[i] || planes[i]%4) return false;
        index_.plane[i].va=planes[i];
    }
    kfd::KfdBuffer buf{};
    unsigned flags=0;
    if (peers) {
#ifdef __linux__
        if (!index_.set_peers(*peers)) return false;
        flags=KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC|KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
#else
        return false;
#endif
    }
    if (!dev_.alloc_vram(0,5*IndexState::limit,flags,buf,peers!=nullptr)) return false;
    owned_vram_.push_back(buf);
    scores_=buf.va; index_mode_=mode;
    return true;
}

bool KfdTp3Backend::enable_compact(const std::string& dir,std::string* err,bool direct_list) {
    if (index_mode_==CsaMode::host || index_.compact || index_.mask_n ||
        !dev_.load_hsaco(0,dir+"/vj_ds41_iq1m_compact.hsaco",err) ||
        !kernel(0,"vj_ds41_iq1m_compact") || !kernel(0,"vj_ds41_iq1m_gather")) return false;
    direct_list_=direct_list;
    index_.compact=true;
    return true;
}

bool KfdTp3Backend::enable_radix(const std::string& dir,std::string* err) {
    if (index_mode_==CsaMode::host || radix_ || index_.mask_n ||
        !dev_.load_hsaco(0,dir+"/vj_ds41_iq1m_radix.hsaco",err)) return false;
    for (auto name:{"vj_ds41_iq1m_wave_score","vj_ds41_iq1m_hist","vj_ds41_iq1m_digit",
                    "vj_ds41_iq1m_count","vj_ds41_iq1m_emit"}) if (!kernel(0,name)) return false;
    if (index_.distributed()) for (unsigned r=1;r<3;r++) {
        if (!dev_.load_hsaco(r,dir+"/vj_ds41_iq1m_radix.hsaco",err) ||
            !kernel(r,"vj_ds41_iq1m_wave_score")) return false;
    }
    radix_=true;
    return true;
}

bool KfdTp3Backend::read_index_image(unsigned n,float* score,uint8_t* mask) {
    return n && score && mask && !index_.compact && index_.mask_n==n &&
        dev_.download_from_vram(0,score,scores_,4ull*n) &&
        dev_.download_from_vram(0,mask,scores_+4ull*IndexState::limit,n);
}

bool KfdTp3Backend::enqueue_radix(const IndexState::Select& b) {
    // Scratch lifetime ends before any CSA/FFN. Query, weights and output
    // occupy bytes [0,18560); both histograms fit above them in ED.
    iqradix::Args a{reinterpret_cast<const float*>(b.score),reinterpret_cast<int32_t*>(b.sel),
        reinterpret_cast<uint8_t*>(b.mask),reinterpret_cast<iqradix::Workspace*>(scratch_[0].ed_f32+32768),
        b.n,0};
    const unsigned problems=1+b.flags;
    const unsigned groups=std::max(a.groups(0),b.flags?a.groups(1):0u);
    auto launch=[&](const char* name,unsigned grid) {
        auto* k=kernel(0,name);
        return k && dev_.enqueue_kernel(0,*k,256*grid,problems,1,256,1,1,&a,sizeof(a),true);
    };
    for (unsigned pass=4;pass;pass--) {
        a.shift=8*(pass-1);
        // Match all three SYSTEM completion releases after peer pushes.
        const bool acquire=pass==4 && index_.distributed() && b.n>=IndexState::split_min;
        if (acquire) dev_.set_dispatch_fences(kfd::kFenceScopeSystem,kfd::kFenceScopeAgent);
        bool queued=launch("vj_ds41_iq1m_hist",groups);
        if (acquire) dev_.set_dispatch_fences(kfd::kFenceScopeAgent,kfd::kFenceScopeAgent);
        if (!queued || !launch("vj_ds41_iq1m_digit",1)) return false;
    }
    if (!launch("vj_ds41_iq1m_count",groups)) return false;
    if (direct_list_ && b.flags==1 && b.n>=IndexState::pack_min) a.shift=iqradix::Args::emit_list;
    return launch("vj_ds41_iq1m_emit",groups);
}

bool KfdTp3Backend::publish_keys(unsigned layer,unsigned first,unsigned count,const uint8_t* src) {
    auto va=index_.address(layer,first,count);
    if (index_mode_==CsaMode::host || !va || !src) return false;
    const unsigned i=IndexState::source(layer);
    for (unsigned r=0;r<(index_.distributed()?3u:1u);r++) {
        auto dst=r?index_.peers[r-1][i]+68ull*first:va;
        if (!dev_.upload_to_vram(r,dst,src,68ull*count)) {
            index_.reset(); // even a failed overwrite may have changed a replica
            return false;
        }
    }
    index_.published(layer,first+count);
    return true;
}

// All readers share one immutable GTT query until the three SYSTEM
// completions. No remote reads: produce into idle Y, then push contiguous
// slices. Rank zero keeps global row order and is the only selector.
bool KfdTp3Backend::split_score(unsigned layer,const IndexState::Score& a,uint64_t stage) {
    const unsigned i=IndexState::source(layer);
    if (i>=4 || layer>20 || !index_.distributed()) return false;
    static_assert(IndexState::limit/3+768<=6*65536);
    unsigned submitted=0;
    for (unsigned r=0;r<3;r++) {
        auto cut=IndexState::cut(a.n,r);
        auto arg=a;
        auto* score=kernel(r,"vj_ds41_iq1m_wave_score");
        if (!score || !cut.rows) break;
        arg.n=cut.rows;
        if (r) {
            arg.q=scratch_[r].ed_f32;
            arg.weights=arg.q+16384;
            arg.key=index_.peers[r-1][i]+68ull*cut.first;
            arg.score=scratch_[r].y_f32;
            dev_.set_dispatch_fences(kfd::kFenceScopeSystem,kfd::kFenceScopeAgent);
            bool queued=enqueue_memcpy_async(r,arg.q,stage,16512);
            dev_.set_dispatch_fences(kfd::kFenceScopeAgent,kfd::kFenceScopeAgent);
            if (!queued) break;
        }
        if (!dev_.enqueue_kernel(r,*score,((arg.n+31)/32)*256,1,1,256,1,1,&arg,36,true) ||
            (r && !enqueue_memcpy_async(r,a.score+4ull*cut.first,arg.score,4ull*arg.n)) ||
            !dev_.submit_batch(r)) break;
        submitted++;
    }
    bool ok=submitted==3;
    for (unsigned r=0;r<submitted;r++) ok=dev_.wait_idle(r) && ok;
    if (!ok) index_.reset();
    return ok;
}

bool KfdTp3Backend::select_keys(unsigned layer,unsigned n,const float* q,const float* w,int32_t* ids) {
    IndexState::Score a{};
    IndexState::Select b{};
    if (!q || !w || !ids || !index_.args(layer,n,scratch_[0].ed_f32,scores_,a,b)) return false;
    auto* p=static_cast<uint8_t*>(host_stage_.host_ptr)+hstage_[0].x_off;
    auto stage=host_stage_.va+hstage_[0].x_off;
    std::memcpy(p,q,16384); std::memcpy(p+16384,w,128);
    const bool wide=radix_ && a.n>=IndexState::pack_min && b.flags<=1;
    // A compacted 1M query has only ~16K keys. The scorer sees every
    // effective row, irrespective of how the selector handles its mask.
    const char* short_wave=std::getenv("VJ_IQ_SHORT_WAVE");
    const bool wave=wide || (radix_ && a.n<IndexState::pack_min && short_wave && !std::strcmp(short_wave,"1"));
    auto* score=kernel(0,wave?"vj_ds41_iq1m_wave_score":"vj_ds41_idx_score_mx4");
    auto* select=kernel(0,"vj_ds41_idx_select");
    __atomic_thread_fence(__ATOMIC_RELEASE);
    // Any unmasked score can overwrite the previous compact workspace.
    if (layer<=20) index_.mask_n=0;
    const bool pack=index_.compact && layer==20 && n>=IndexState::pack_min;
    // Score has 44 explicit bytes, or just 36 for fixed 32x128.
    if (!score || !select || !enqueue_memcpy_async(0,a.q,stage,16512) || !stamp(0,layer,nullptr)) return false;
    if (wide && index_.distributed() && n>=IndexState::split_min) {
        if (!split_score(layer,a,stage)) return false;
    } else if (!dev_.enqueue_kernel(0,*score,(wave?(a.n+31)/32:a.n)*256,1,1,256,1,1,&a,wave?36:44,true)) {
        return false;
    }
    const char* compact_radix=a.n!=n?std::getenv("VJ_IQ_COMPACT_RADIX"):nullptr;
    const bool use_compact_radix=radix_ && a.n!=n && b.flags==0 && compact_radix && !std::strcmp(compact_radix,"1");
    const char* mid_radix=a.n>16384 && a.n<IndexState::pack_min?std::getenv("VJ_IQ_MID_RADIX"):nullptr;
    const bool use_mid_radix=radix_ && b.flags<=1 && mid_radix && !std::strcmp(mid_radix,"1");
    if (!stamp(0,layer,"idx_score") ||
        !((wide || use_compact_radix || use_mid_radix)?enqueue_radix(b):dev_.enqueue_kernel(0,*select,256,1,1,256,1,1,&b,sizeof(b),true)) ||
        !stamp(0,layer,"idx_select") ||
        !enqueue_memcpy_async(0,stage,b.sel,2048)) return false;
    if (pack) {
        auto* scan=kernel(0,"vj_ds41_iq1m_compact");
        auto* gather=kernel(0,"vj_ds41_iq1m_gather");
        struct {uint64_t mask,list; uint32_t rows;} c{b.mask,scores_+IndexState::list_offset,n};
        struct {uint64_t key,list,out; uint32_t rows;} d{a.key,c.list,scores_+IndexState::packed_offset,n};
        // Compact consumers never read mask bytes. The same allocation is
        // now the gather list; an old emit's byte mask cannot encode 2048.
        if (wide && direct_list_) c.list=d.list=b.mask;
        else if (!scan || !dev_.enqueue_kernel(0,*scan,256,1,1,256,1,1,&c,20,true)) return false;
        if (!gather ||
            !dev_.enqueue_kernel(0,*gather,2048*256,1,1,256,1,1,&d,28,true) ||
            !enqueue_memcpy_async(0,stage+2048,c.list,sizeof(index_.blocks)) ||
            !stamp(0,layer,"idx_pack")) return false;
    }
    if (!dev_.submit_batch(0) || !dev_.wait_idle(0)) return false;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    std::memcpy(ids,p,2048);
    if (pack) {
        std::memcpy(index_.blocks,p+2048,sizeof(index_.blocks));
        if (!index_.list_valid(n)) return false;
    }
    if (a.n!=n) return index_.remap(ids,n);
    if (!IndexState::valid(ids,n)) return false;
    if (layer==20) index_.mask_n=n;
    return true;
}

bool KfdTp3Backend::enable_hc(const std::string& dir,CsaMode mode,std::string* err) {
    if (!initialized_ || hc_mode_!=CsaMode::host || !host_stage_.host_ptr || hidden_!=5120 ||
        !dev_.load_hsaco(0,dir+"/vj_ds41_hc_pre_v2.hsaco",err) || !kernel(0,"vj_ds41_hc_pre_v2")) return false;
    hc_mode_=mode;
    return true;
}

bool KfdTp3Backend::start_mri() {
    if ((!chained_ && index_mode_==CsaMode::host) || !fp32_act_ref_ || tracing_) return false;
    for (unsigned r=0;r<3;r++) {
        auto& p=profiles_[r];
        p.trace.n=0;
        if (!(p.clock=kernel(r,"vj_kfd_stamp_realtime"))) return false;
        if (!p.buf.handle && !dev_.alloc_vram(r,IqMri::limit*8,0,p.buf,false)) return false;
    }
    tracing_=true;
    return true;
}

bool KfdTp3Backend::stamp(unsigned r,unsigned layer,const char* tag) {
    if (!tracing_) return true;
    auto& p=profiles_[r];
    struct { uint64_t va; uint32_t idx,pad; } a{p.buf.va,p.trace.n,0};
    // Same 12 explicit bytes as vm_engine's VJ_DS41_TAG_MRI.
    return p.trace.mark(layer,tag) && dev_.enqueue_kernel(r,*p.clock,1,1,1,1,1,1,&a,12,true);
}

bool KfdTp3Backend::finish_mri(std::ostream& out,unsigned pos) {
    if (!tracing_) return false;
    tracing_=false;
    std::array<uint64_t,IqMri::limit> ticks;
    for (unsigned r=0;r<3;r++) {
        auto& p=profiles_[r];
        if (!chained_ && r) continue; // standalone rank-zero index probe
        if (!dev_.download_from_vram(r,ticks.data(),p.buf.va,p.trace.n*8) ||
            !p.trace.save(out,ticks.data(),pos,r)) return false;
        if (!r) {
            const char* gaps=std::getenv("VJ_IQ_GAPS");
            if (gaps && !std::strcmp(gaps,"1")) report_gaps(p.trace,ticks.data(),pos,stderr);
        }
    }
    return true;
}

bool KfdTp3Backend::enable_peer_post(const std::string& dir,std::string* err,bool resident_carry) {
#ifdef __linux__
    if (!chained_ || !fp32_act_ref_ || peer_post() || streams_.handle || kv_cursor_ ||
        hc_mode_==CsaMode::host || !dev_.load_hsaco(0,dir+"/vj_ds41_iq1m_peer_post.hsaco",err) ||
        !kernel(0,"vj_ds41_iq1m_peer_post")) return false;
    // Same COH-WC payload mapping as KFD P2P. No flags: existing SYSTEM
    // completion packets on all three queues order every gather.
    if (!dev_.alloc_vram(0,192*1024,0,streams_,false) ||
        !dev_.alloc_vram(0,64*1024,KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC|KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,mail_,true)) return false;
    const auto* mirror=std::getenv("VJ_IQ_MIRROR");
    const auto* stripe=std::getenv("VJ_IQ_STRIPE");
    const bool mix=mirror && !std::strcmp(mirror,"1");
    stripe_=stripe && !std::strcmp(stripe,"1");
    const auto* balance=std::getenv("VJ_IQ_BALANCE");
    balance_=balance && !std::strcmp(balance,"1");
    if (balance_ && (mix || stripe_ || resident_carry)) return false;
#if !defined(__SSE2__) || defined(__FAST_MATH__)
    if (balance_) return false;
#endif
    if (mix || stripe_) {
        if ((mix && stripe_) || resident_carry || !dev_.load_hsaco(2,dir+"/vj_ds41_iq1m_peer_post.hsaco",err) ||
            !dev_.load_hsaco(2,dir+"/vj_ds41_hc_pre_v2.hsaco",err) ||
            !dev_.alloc_vram(2,64*1024,KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC|KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,mirror_mail_,true) ||
            !dev_.alloc_vram(2,stripe_?HcStripe::bytes:192*1024+80*mirror_site_bytes,0,mirror_,false)) return false;
    }
    resident_carry_=resident_carry;
    return true;
#else
    (void)dir; (void)err; (void)resident_carry;
    return false;
#endif
}

bool KfdTp3Backend::send_row(unsigned r,uint64_t src,uint64_t stage,size_t n) {
    if (!flow_.push) return enqueue_memcpy_async(r,stage,src,n);
    if (!peer_post() || r>=3 || n!=(flow_.attention?20484u:20480u)) return false;
    // Finish both posted writes before the producer SYSTEM release.
    // Neither HC consumer may read the other consumer's mailbox.
    return enqueue_memcpy_async(r,mail_.va+20992*r,src,n) &&
           (!mirror_mail_.handle || enqueue_memcpy_async(r,mirror_mail_.va+20992*r,src,n)) &&
           (!flow_.shadow || enqueue_memcpy_async(r,stage,src,n));
}

bool KfdTp3Backend::enable_prepare(const std::string& dir,std::string* err) {
    if (!inputs_ || !peer_post() || prepare_ || kv_cursor_ ||
        !dev_.load_hsaco(0,dir+"/vj_ds41_iq1m_prepare.hsaco",err) ||
        !kernel(0,"vj_ds41_iq1m_prepare")) return false;
    prepare_=true;
    return true;
}

bool KfdTp3Backend::hc_pre(const HcSite& h) {
    hc_activation_=0;
    if (bool(h.router)!=bool(h.logits) || (h.router && !joined_) ||
        (h.inputs && (!inputs_ || h.router || !h.inputs->valid()))) return false;
    auto w=h.weights;
    if (hc_mode_==CsaMode::host || !w.fn || !w.scale || !w.base || !w.norm || !h.stream || !h.carry ||
        !h.pre || !h.post || !h.comb || !h.y) return false;
    // HC pre v2 uses scratch through byte 22547; reserve the last dword of
    // its zeroed 24 KiB span for status, immediately before the result.
    constexpr size_t xbytes=HcCarry::stream;
    const HcCarry layout{resident_carry_,h.flow.attention,h.flow.consume};
    auto* prep=h.inputs ? h.inputs->prep : nullptr;
    const bool trim=reuse_stage_ && h.flow.direct() && h.inputs && !prep &&
                    h.inputs->may_skip_y && h.inputs->count()==2;
    // Trimmed readback is status + coefficients + QA/KV. The normalized
    // input remains in VRAM after the two projections, never overlapping them.
    constexpr size_t qa_kv_bytes=(1280+512)*sizeof(float);
    const size_t out=trim ? layout.y() : layout.output();
    const bool compact=prep && !prep->shadow;
    // In production put packed QA/window directly after HC coefficients,
    // moving y and the raw projections past the end of the readback. Shadow
    // retains y + raw and appends the prepared result for local comparison.
    constexpr size_t packed=sizeof(vjiqprep::Packed), trig=180*1024;
    static_assert(HcCarry::status+116+20480+7168+packed<trig && trig+256<=65536*4);
    if (prep && (!prepare_ || !h.flow.attention || h.inputs->count()!=2 ||
                 !prep->qa_weight || !prep->kv_weight || !(h.norm_eps>0))) return false;
    auto* p=static_cast<uint8_t*>(host_stage_.host_ptr)+hstage_[0].y_off;
    auto stage=host_stage_.va+hstage_[0].y_off;
    const auto& edge=h.flow;
    if (peer_post()) {
        if (hc_stage_.mask || edge.consume!=flow_.push || ready_mask_!=(edge.consume?7u:0u) ||
            (edge.consume && edge.attention==flow_.attention) || (!edge.consume && !edge.attention) ||
            (edge.attention && !edge.push) || bool(edge.retire)==edge.push) return false;
    } else if (edge.consume || edge.push || edge.retire) return false;
    // All four HC v2 counters self-reset before kernel completion. Only a
    // successfully checked peer edge may reuse them; every restart clears them.
    const bool feedback=balance_ && edge.consume;
    if (feedback) HcBalance::pack(p,mirror_state_,h.carry);
    else if (layout.upload()) {
        if (!edge.consume) std::memcpy(p,h.stream,xbytes);
        std::memcpy(p+xbytes,h.carry,16);
        std::memset(p+xbytes+16,0,layout.skip()+layout.upload()-xbytes-16);
    }
    const bool partner=mirror_.handle!=0;
    const bool mirror=partner && !stripe_;
    const char* fuse=partner ? std::getenv("VJ_IQ_GATHER") : nullptr;
    const bool fused=edge.consume && fuse && !std::strcmp(fuse,"1");
    const bool gather=fused && mirror;
    const HcStripe stripe{edge.attention};
    const unsigned mirror_layer=(kv_cursor_+(edge.attention?0:39))%40;
    const unsigned slot=2*mirror_layer+!edge.attention;
    const auto replica=mirror_.va+(stripe_?stripe.offset(mirror_layer):192*1024+slot*mirror_site_bytes);
    auto* p2=static_cast<uint8_t*>(host_stage_.host_ptr)+hstage_[2].y_off;
    const auto stage2=host_stage_.va+hstage_[2].y_off;
    if (stripe_) {
        if (!partner || prep || resident_carry_ || (edge.attention ?
            !h.inputs || !h.inputs->contiguous_qa_kv() : !h.router)) return false;
        const auto src=edge.attention?h.inputs->weights[0]:h.router;
        if (!replica_source_[slot]) {
            // Preloaded image only supplies device handles. Copy once at a
            // drained boundary; never register a new user pointer with KFD.
            std::vector<uint8_t> tmp(stripe.weights());
            if (!dev_.download_from_vram(0,tmp.data(),src+stripe.weights(),stripe.weights()) ||
                !dev_.upload_to_vram(2,replica,tmp.data(),stripe.weights()) ||
                !dev_.download_from_vram(0,tmp.data(),w.norm,stripe.norm) ||
                !dev_.upload_to_vram(2,replica+stripe.weights(),tmp.data(),stripe.norm)) return false;
            replica_source_[slot]=src;
        }
        if (replica_source_[slot]!=src) return false;
        std::memcpy(p2+layout.skip(),p+layout.skip(),layout.upload());
        if (edge.consume) mirror_state_.append(p2);
        if (fused) std::memset(p2+layout.status,0xff,4);
    } else if (mirror) {
        if (!h.host_fn || !h.host_scale || !h.host_base || resident_carry_) return false;
        // Populate once at the first (drained) visit, never on a hot step.
        if (!replica_source_[slot]) {
            if (!dev_.upload_to_vram(2,replica,h.host_fn,24*81920) ||
                !dev_.upload_to_vram(2,replica+24*81920,h.host_scale,12) ||
                !dev_.upload_to_vram(2,replica+24*81920+4096,h.host_base,96)) return false;
            replica_source_[slot]=w.fn;
        }
        if (replica_source_[slot]!=w.fn) return false;
        // Rank zero's upload is also its readback destination. Do not rely
        // on the two queues reading it before either starts overwriting it.
        if (!edge.consume) std::memcpy(p2,p,layout.upload());
        else {
            mirror_state_.append(p);
            // Old collapse-only objects leave this poison intact. Only a
            // gather-aware grid can publish a checked status for this edge.
            if (gather) std::memset(p+layout.status,0xff,4);
        }
    }
    vjhcv2::VjDs41HcPreV2Args a{};
    a.x=peer_post()?streams_.va:scratch_[0].ed_f32;
    a.pre_in=a.x+(feedback?HcBalance::input:layout.input()); a.scratch=a.x+xbytes+16;
    a.hc_fn=w.fn; a.hc_scale=w.scale; a.hc_base=w.base; a.norm_w=w.norm;
    a.status=a.x+layout.status; a.pre=a.status+layout.pre(edge.attention);
    a.post=a.status+layout.post(); a.comb=a.post+16;
    a.y=a.status+layout.y()+(compact?packed:trim?qa_kv_bytes:0);
    if (prep) std::memcpy(p+trig,prep->cs,sizeof(prep->cs));
    a.n=1; a.dim=5120; a.iters=balance_?0:h.iters; a.flags=1; a.hc_eps=h.hc_eps; a.norm_eps=h.norm_eps;
    auto* k=kernel(0,"vj_ds41_hc_pre_v2");
    __atomic_thread_fence(__ATOMIC_RELEASE);
    size_t skip=feedback?HcBalance::input:layout.skip();
    // Only peer flow names the two HC sites. Attention advances kv_cursor_
    // between them, so its FFN site belongs to the previous cursor.
    auto tick=[&](const char* attn,const char* ffn) {
        return !tracing_ || !peer_post() || (edge.attention ? stamp(0,kv_cursor_%40,attn) : ffn_stamp(0,ffn));
    };
    if (!k || !tick(nullptr,nullptr)) return false;
    const auto upload=feedback?HcBalance::bytes:layout.upload()+(mirror && edge.consume ? HcMirror::coefficients : 0);
    if (upload && (!enqueue_memcpy_async(0,a.x+skip,stage+skip,upload) ||
                            !tick("a_upload","f_upload"))) return false;
    if (edge.consume && !gather) {
        // Previous coefficients remain live across any scratch clear, up to
        // this barrier. CSA producers also pushed a trailing status word.
        struct { uint64_t mail,x,post,status; } arg{mail_.va,a.x,a.post,flow_.attention?a.status:0};
        const auto* post=kernel(0,"vj_ds41_iq1m_peer_post");
        // Match all three SYSTEM completion releases with a SYSTEM
        // acquire on the consumer. This backend is the sole queue owner.
        dev_.set_dispatch_fences(kfd::kFenceScopeSystem,kfd::kFenceScopeAgent);
        bool queued=post && dev_.enqueue_kernel(0,*post,5120,1,1,256,1,1,&arg,sizeof(arg),true);
        dev_.set_dispatch_fences(kfd::kFenceScopeAgent,kfd::kFenceScopeAgent);
        if (!queued || !tick("ffn_post","attn_post")) return false;
    }
    // Keep collapse and mix in the same grid: separate packets serialized
    // against the projection on gfx906 (proofs/flow-mix/RESULT.md).
    const auto* local=std::getenv("VJ_IQ_ISLAND");
    const bool island=local && !std::strcmp(local,"1");
    if (partner && island) return false;
    if (island) a.flags|=vjhcv2::kIsland;
    if (mirror) a.flags|=vjhcv2::kCollapseOnly;
    if (gather) {
        a.flags|=vjhcv2::kGather;
        a.hc_fn=mail_.va;
        a.hc_scale=flow_.attention ? 1 : 0;
        dev_.set_dispatch_fences(kfd::kFenceScopeSystem,kfd::kFenceScopeAgent);
    }
    bool queued=dev_.enqueue_kernel(0,*k,(island?49:44)*256,1,1,256,1,1,&a,sizeof(a),true);
    if (gather) dev_.set_dispatch_fences(kfd::kFenceScopeAgent,kfd::kFenceScopeAgent);
    if (!queued || !tick("a_pre","f_pre")) return false;
    // Neither the reference GEMV nor either async FFN phase writes this
    // HC workspace (ED or private stream slab). Append outputs to HC.
    size_t extra=0;
    const bool wide=h.router && wide_router(stripe_);
    auto project=[&](auto g,const char* symbol,uint64_t weight,unsigned rows,bool full=false) {
        g.w_ptr=weight; g.x_f32=a.y; g.y_out=(trim?a.status+out:a.y+20480)+extra;
        extra+=rows*sizeof(float); // retain space for the suffix before compressor outputs
        if (stripe_ && extra==2*stripe.tail()) rows=stripe.rows();
        g.rows=g.y_stride=rows; g.cols=g.x_stride=5120; g.m_tokens=1;
        g.abi=ds41_iq1m_dense_abi::kDenseAbiMagic;
        const auto* op=kernel(0,symbol);
        return op && dev_.enqueue_kernel(0,*op,(rows/(full?4:8))*256,1,1,256,1,1,&g,sizeof(g),true);
    };
    using namespace ds41_iq1m_dense_abi;
    DenseBf16Args router{};
    if (wide) router.pad0=64;
    if (h.router && (!project(router,"vj_ds41_iq1m_dense_bf16",h.router,384,wide) ||
                     !tick(nullptr,"router"))) return false;
    if (h.inputs) {
        DenseF32Args q{}; q.n_groups=1;
        // Both tensors have exactly 5120 Q8_0 columns. The QA/KV split
        // is on a workgroup boundary; output remains [1280,512,...].
        const bool pair=h.inputs->contiguous_qa_kv();
        // The tagged group count and the four-row grid belong together: the
        // kernel rejects neither alone, so set both from the same switch.
        const auto* rows64=std::getenv("VJ_IQ_QA64");
        const bool full=pair && !stripe_ && rows64 && !std::strcmp(rows64,"1");
        auto joined=q;
        if (full) joined.n_groups=0x80000001u;
        if (pair && (!project(joined,"vj_ds41_iq1m_dense_q8_0_f32",h.inputs->weights[0],1792,full) ||
                     !tick("qa_kv",nullptr))) return false;
        for (unsigned j=pair?2:0;j<h.inputs->count();++j) {
            uint64_t weight=h.inputs->weights[j];
            if (j<2 ? !project(q,"vj_ds41_iq1m_dense_q8_0_f32",weight,j?512:1280)
                    : !project(DenseBf16Args{},"vj_ds41_iq1m_dense_bf16",weight,512)) return false;
            static constexpr const char* names[]={"qa","kv","comp_value","comp_gate"};
            if (!tick(names[j],nullptr)) return false;
        }
    }
    const size_t packed_at=compact ? layout.y() : out+extra;
    if (prep) {
        const auto* op=kernel(0,"vj_ds41_iq1m_prepare");
        vjiqprep::Args args{a.y+20480,prep->qa_weight,prep->kv_weight,stage+trig,a.status+packed_at,h.norm_eps,0};
        if (!op || !dev_.enqueue_kernel(0,*op,512,1,1,256,1,1,&args,sizeof(args),true) ||
            !tick("prepare",nullptr)) return false;
    }
    size_t prefix=edge.consume && (edge.shadow || edge.retire)?layout.status:0;
    if (!enqueue_memcpy_async(0,stage,a.status-prefix,prefix+packed_at+(prep?packed:0)) ||
        !tick("a_download","f_download")) return false;
    if (partner) {
        auto b=a;
        b.flags=1; b.x=mirror_.va; b.scratch=b.x+xbytes+16;
        b.hc_fn=replica; b.hc_scale=replica+24*81920; b.hc_base=b.hc_scale+4096;
        b.pre_in=b.norm_w=b.y=0; // the mix-only grid never collapses
        b.status=b.x+layout.status; b.pre=b.status+4; b.post=b.status+20; b.comb=b.post+16;
        const auto* mix=kernel(2,"vj_ds41_hc_pre_v2");
        const unsigned layer=mirror_layer;
        if (!mix || !stamp(2,layer,nullptr)) return false;
        if (stripe_) {
            b.pre_in=b.x+layout.input(); b.norm_w=replica+stripe.weights();
            b.y=b.status+layout.y()+stripe.tail();
            b.flags|=vjhcv2::kCollapseOnly;
            if (!enqueue_memcpy_async(2,b.x+skip,stage2+skip,
                                      layout.upload()+(edge.consume?HcMirror::coefficients:0))) return false;
        } else if (!edge.consume && !enqueue_memcpy_async(2,b.x,stage2,layout.upload())) return false;
        if (edge.consume && !(stripe_ && fused)) {
            // Same immutable three rows in local VRAM with SYSTEM acquire.
            // Rank zero alone propagates the producer status to the host.
            struct { uint64_t mail,x,post,status; } arg{mirror_mail_.va,b.x,b.post,0};
            const auto* post=kernel(2,"vj_ds41_iq1m_peer_post");
            dev_.set_dispatch_fences(kfd::kFenceScopeSystem,kfd::kFenceScopeAgent);
            bool queued=post && dev_.enqueue_kernel(2,*post,5120,1,1,256,1,1,&arg,sizeof(arg),true);
            dev_.set_dispatch_fences(kfd::kFenceScopeAgent,kfd::kFenceScopeAgent);
            if (!queued) return false;
        }
        if (!stamp(2,layer,"mirror_input")) return false;
        if (stripe_ && fused) {
            b.flags|=vjhcv2::kGather; b.hc_fn=mirror_mail_.va; b.hc_scale=0;
            dev_.set_dispatch_fences(kfd::kFenceScopeSystem,kfd::kFenceScopeAgent);
        }
        bool sent=dev_.enqueue_kernel(2,*mix,(stripe_?44:24)*256,1,1,256,1,1,&b,sizeof(b),true);
        if (stripe_ && fused) dev_.set_dispatch_fences(kfd::kFenceScopeAgent,kfd::kFenceScopeAgent);
        if (!sent || !stamp(2,layer,stripe_?"stripe_pre":"mirror_mix")) return false;
        if (stripe_) {
            auto tail=[&](auto g,const char* symbol) {
                g.w_ptr=replica; g.x_f32=b.y; g.y_out=b.status+layout.y();
                g.rows=g.y_stride=stripe.rows(); g.cols=g.x_stride=5120; g.m_tokens=1;
                g.abi=kDenseAbiMagic;
                const auto* op=kernel(2,symbol);
                return op && dev_.enqueue_kernel(2,*op,(g.rows/8)*256,1,1,256,1,1,&g,sizeof(g),true);
            };
            DenseF32Args q{}; q.n_groups=1;
            if (!(edge.attention ? tail(q,"vj_ds41_iq1m_dense_q8_0_f32") :
                                  tail(DenseBf16Args{},"vj_ds41_iq1m_dense_bf16")) ||
                !stamp(2,layer,edge.attention?"stripe_qa":"stripe_router")) return false;
        }
        const auto lead=edge.consume && edge.shadow ? layout.status : 0;
        if (!enqueue_memcpy_async(2,stage2,b.status-lead,lead+layout.y()+(stripe_?stripe.tail():0)) ||
            !stamp(2,layer,"mirror_return")) return false;
    }
    if (!dev_.submit_batch(0)) return false;
    const bool peer_submitted=partner && dev_.submit_batch(2);
    bool ok=dev_.wait_idle(0);
    if (partner) ok=peer_submitted && dev_.wait_idle(2) && ok;
    if (!ok) return false;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (stripe_) {
        if (!stripe.join(mirror_state_,p,p2,prefix,edge.consume && edge.shadow,out)) return false;
    } else if (mirror) {
        const bool compare=edge.consume && edge.shadow;
        if (!mirror_state_.join(p+(compare?0:prefix),p2,compare)) return false;
    }
    if (prefix) {
        if (edge.shadow && std::memcmp(p,h.stream,xbytes)) {
            std::fprintf(stderr,"peer HC mismatch at cursor=%llu attention=%d\n",
                         static_cast<unsigned long long>(kv_cursor_),int(edge.attention));
            return false;
        }
        if (edge.retire) std::memcpy(edge.retire,p,xbytes);
        p+=prefix;
    }
    uint32_t status;
    std::memcpy(&status,p,4);
    if (status || !layout.valid(p,h.carry)) return false;
    flow_=edge; flow_.retire=nullptr; ready_mask_=0;
    std::memcpy(h.pre,p+layout.pre(edge.attention),16); std::memcpy(h.post,p+layout.post(),16);
    std::memcpy(h.comb,p+layout.post()+16,64);
#ifdef __SSE2__
    if (balance_) {
        HcBalance::finish(h.comb,h.iters,h.hc_eps);
        std::memcpy(mirror_state_.previous,h.post,16);
        std::memcpy(mirror_state_.previous+16,h.comb,64);
    }
#endif
    if (!compact) {
        if (!trim) std::memcpy(h.y,p+layout.y(),20480);
        if (h.inputs) std::memcpy(h.inputs->data,p+out,extra);
    }
    if (prep) std::memcpy(&prep->result,p+packed_at,packed);
    if (h.router) {
        std::memcpy(h.logits,p+out,1536);
        hc_activation_=a.y;
        if (reuse_stage_ && edge.direct()) hc_stage_.publish(h.y,stage+layout.y());
    }
    return true;
}

bool KfdTp3Backend::enable_csa(const std::string& dir,CsaMode mode,std::string* err) {
    if (!initialized_ || mode_!=CsaMode::host || !host_stage_.host_ptr || hidden_!=5120) return false;
    if (mode==CsaMode::host) return true;
    for (unsigned r=0;r<3;++r)
        if (!dev_.load_hsaco(r,dir+"/vj_ds41_iq1m_csa_f32.hsaco",err) ||
            !kernel(r,"vj_ds41_iq1m_csa_f32")) return false;
    mode_=mode;
    return true;
}

bool KfdTp3Backend::enable_kv(const KvPlanes& planes) {
    if (mode_==CsaMode::host || index_mode_==CsaMode::host || rings_[0]) return false;
    for (auto& rank:planes) for (auto va:rank) if (!va || va%8) return false;
    std::array<uint64_t,3> rings{};
    for (unsigned r=0;r<3;r++) {
        kfd::KfdBuffer buf{};
        if (!dev_.alloc_vram(r,CsaFrame::ring_total,0,buf,false)) return false;
        owned_vram_.push_back(buf);
        rings[r]=buf.va;
    }
    kv_=planes; rings_=rings;
    return true;
}

bool KfdTp3Backend::enable_chain(const std::string& dir,std::string* err) {
    if (!rings_[0] || !fp32_act_ref_ || chained_ || kv_cursor_) return false;
    for (unsigned r=0;r<3;r++) {
        if (r && !dev_.load_hsaco(r,dir+"/vj_ds41_iq1m_index.hsaco",err)) return false;
        if (!kernel(r,"vj_ds41_rope_tail") || !kernel(r,"vj_ds41_iq1m_dense_q5k_f32")) return false;
    }
    chained_=true;
    return true;
}

bool KfdTp3Backend::attention(const CsaFrame& f) {
    const bool resident=rings_[0]!=0;
    if (chained_!=bool(f.inv_freq) || (peer_post() && (!flow_.attention || !flow_.push || ready_mask_))) return false;
    CsaFrame::Chain plans[3]{};
    if (mode_==CsaMode::host || (resident && !f.ordered(kv_cursor_))) return false;
    // Dense Q is drained; borrow the entire same-rank staging span and ED scratch
    // until context + trailing status have been read back. No live FFN slots.
    vjds41spec::MlaLatentArgs a[3]{};
    uint8_t* p[3];
    for (unsigned r=0;r<3;++r) {
        auto h=hstage_[r];
        p[r]=static_cast<uint8_t*>(host_stage_.host_ptr)+h.x_off;
        auto out=scratch_[r].ed_f32;
        // The shared CSA validator requires a nonzero compressed VA even on
        // window-only layers, where cmp_visible=0 prevents any plane access.
        CsaFrame::Resident live{rings_[r],f.source()?kv_[r][IndexState::source(f.source())]:rings_[r]};
        if (!f.pack(r,p[r],h.y_off+65536*4-h.x_off,out+f.result(r)-4,out,a[r],resident?&live:nullptr)) return false;
        if (chained_ && !f.bind(r,a[r],scratch_[r].x_f32,scratch_[r].y_f32,plans[r])) return false;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    // The chained frame validator guarantees 24/16/24 heads. Publish
    // both long slices first, without changing any buffer or sum order.
    const char* critical=chained_?std::getenv("VJ_IQ_CRITICAL"):nullptr;
    const unsigned natural[]={0,1,2}, longest[]={2,0,1};
    const auto& order=critical && !std::strcmp(critical,"1") ? longest : natural;
    unsigned submitted=0;
    for (unsigned r:order) {
        auto stage=host_stage_.va+hstage_[r].x_off;
        auto* k=kernel(r,"vj_ds41_iq1m_csa_f32");
        if (!k || !stamp(r,f.layer,nullptr) || !stamp(r,f.layer,"empty") ||
            !enqueue_memcpy_async(r,a[r].status,stage,f.bytes(r,resident))) break;
        if (resident) {
            // All launch dependencies are queue barriers. The engine reserved
            // this row before publishing its matching index key on rank zero.
            uint64_t row=a[r].status+f.header+f.input(r);
            if (!enqueue_memcpy_async(r,a[r].win+528*(f.pos%128),row,528)) break;
            if (f.emitted && !enqueue_memcpy_async(r,a[r].cmp+288ull*(f.visible-1),row+528,288)) break;
        }
        auto dense=[&](const CsaFrame::Dense& d) {
            auto* gemv=kernel(r,"vj_ds41_iq1m_dense_q5k_f32");
            return gemv && dev_.enqueue_kernel(r,*gemv,(d.rows/8)*256,d.n_groups,1,256,1,1,&d,sizeof(d),true);
        };
        auto rotate=[&](const CsaFrame::Rope& ro) {
            auto* rope=kernel(r,"vj_ds41_rope_tail");
            return rope && dev_.enqueue_kernel(r,*rope,ro.rows*32,1,1,256,1,1,&ro,36,true);
        };
        auto& plan=plans[r];
        auto tick=[&](const char* name){ return !tracing_ || stamp(r,f.layer,name); };
        if (!tick("attn_inputs")) break;
        if (chained_ && (!dense(plan.qb) || !tick("qb") || !rotate(plan.forward) || !tick("rope"))) break;
        // Use the short path below one full window of compressed picks.
        unsigned grid=256*a[r].heads;
        if (split_csa_ && f.selected>=128) grid=CsaFrame::split_grid(a[r],scratch_[r].ed_f32);
        if (!dev_.enqueue_kernel(r,*k,grid,1,1,256,1,1,&a[r],sizeof(a[r]),true) || !tick("csa")) break;
        if (chained_ && (!rotate(plan.inverse) || !tick("inverse") || !dense(plan.oa) || !tick("oa") ||
                         !dense(plan.ob) || !tick("ob"))) break;
        if (!send_row(r,scratch_[r].ed_f32,stage,f.result(r)) || !tick("attn_return") || !dev_.submit_batch(r)) break;
        ++submitted;
    }
    bool ok=submitted==3;
    for (unsigned i=0;i<submitted;++i) ok=dev_.wait_idle(order[i]) && ok;
    if (!ok) return false;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (flow_.push) ready_mask_=7;
    for (unsigned r=0;!flow_.direct() && r<3;++r) {
        uint32_t status;
        std::memcpy(&status,p[r]+f.result(r)-4,4);
        if (status) return false;
        std::memcpy(f.rank[r].out,p[r],f.result(r)-4);
    }
    if (resident) ++kv_cursor_;
    return true;
}

bool KfdTp3Backend::run_dense_tp3_parallel(const Tp3DenseOp* ops, uint32_t n_ops) {
    if (!ops || n_ops == 0) return true;
    if (ops[0].index_pair) {
        if (n_ops!=2 || !IndexPair::valid(ops) || !supports_async_ffn() || hidden_!=5120 ||
            dev_.drain_requested()) return false;
        const auto* k=kernel(0,"vj_ds41_iq1m_dense_bf16");
        if (!k) return false;
        auto* p=static_cast<uint8_t*>(host_stage_.host_ptr);
        const auto& stage=hstage_[0];
        const auto& sc=scratch_[0];
        IndexPair::pack(p+stage.x_off,ops);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (!enqueue_memcpy_async(0,sc.x_f32,host_stage_.va+stage.x_off,IndexPair::input*4)) return false;
        for (unsigned j=0;j<2;++j) {
            ds41_iq1m_dense_abi::DenseBf16Args a{};
            a.w_ptr=ops[j].w_handle;
            a.x_f32=sc.x_f32+j*1280*4; a.y_out=sc.y_f32+j*4096*4;
            a.rows=a.y_stride=ops[j].rows; a.cols=a.x_stride=ops[j].cols;
            a.m_tokens=1; a.abi=ds41_iq1m_dense_abi::kDenseAbiMagic;
            if (!dev_.enqueue_kernel(0,*k,(a.rows/8)*256,1,1,256,1,1,&a,sizeof(a),true)) return false;
        }
        if (!enqueue_memcpy_async(0,host_stage_.va+stage.y_off,sc.y_f32,IndexPair::output*4) ||
            !dev_.submit_batch(0) || !dev_.wait_idle(0)) return false;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        IndexPair::unpack(p+stage.y_off,ops);
        return true;
    }
    // Fallback to sequential base implementation if async staging is unavailable or ops share a rank / M > 1.
    bool can_parallel = supports_async_ffn() && n_ops <= kTpWorld;
    bool rank_used[kTpWorld] = {false, false, false};
    const uint64_t hx_cap = std::max<uint64_t>(hidden_, 16384ull);
    const uint64_t hy_cap = std::max<uint64_t>(hidden_, 65536ull);
    for (uint32_t i = 0; i < n_ops && can_parallel; ++i) {
        const auto& op = ops[i];
        const uint32_t ng = op.n_groups ? op.n_groups : 1u;
        if (op.rank >= kTpWorld || rank_used[op.rank] || !op.w_handle || !op.x_in || !op.y_out || op.m_tokens != 1u) {
            can_parallel = false;
            break;
        }
        if (uint64_t(ng) * op.cols > hx_cap || uint64_t(ng) * op.rows > hy_cap) {
            can_parallel = false;
            break;
        }
        if (op.ggml_type == static_cast<uint32_t>(GgmlType::BF16) && ng != 1u) {
            can_parallel = false;
            break;
        }
        rank_used[op.rank] = true;
    }
    if (!can_parallel) return ComputeBackend::run_dense_tp3_parallel(ops, n_ops);

    // Phase 1: stage inputs into host_stage_, enqueue async H2D + grouped/ungrouped GEMV + async D2H,
    // and ring doorbell on ALL active ranks BEFORE waiting on any rank!
    bool submitted[kTpWorld] = {false, false, false};
    auto drain_on_err = [&]() -> bool {
        for (uint32_t r = 0; r < kTpWorld; ++r) {
            if (submitted[r]) (void)dev_.wait_idle(r);
        }
        return false;
    };

    for (uint32_t i = 0; i < n_ops; ++i) {
        const auto& op = ops[i];
        const uint32_t r = op.rank;
        const uint32_t ng = op.n_groups ? op.n_groups : 1u;
        const size_t x_bytes = size_t(ng) * op.cols * sizeof(float);
        const size_t y_bytes = size_t(ng) * op.rows * sizeof(float);
        const RankScratch& sc = scratch_[r];

        std::memcpy(static_cast<uint8_t*>(host_stage_.host_ptr) + hstage_[r].x_off, op.x_in, x_bytes);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (!enqueue_memcpy_async(r, sc.x_f32, host_stage_.va + hstage_[r].x_off, x_bytes)) return drain_on_err();

        if (op.ggml_type == static_cast<uint32_t>(GgmlType::BF16)) {
            const auto* k = kernel(r, "vj_ds41_iq1m_dense_bf16");
            if (!k) return drain_on_err();
            ds41_iq1m_dense_abi::DenseBf16Args a{};
            a.w_ptr = op.w_handle; a.x_f32 = sc.x_f32; a.y_out = sc.y_f32;
            a.rows = op.rows; a.cols = op.cols; a.m_tokens = 1;
            a.x_stride = op.cols; a.y_stride = op.rows; a.add_to_out = 0;
            a.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
            const DispatchGrid g = make_workitem_grid((op.rows + 7u) >> 3, 1u);
            if (!g.valid() || !dev_.enqueue_kernel(r, *k, g.grid_x, g.grid_y, g.grid_z,
                                                   g.block_x, g.block_y, g.block_z, &a, sizeof(a), true))
                return drain_on_err();
        } else if (fp32_act_ref_) {
            const bool is_q5k = (op.ggml_type == static_cast<uint32_t>(GgmlType::Q5_K));
            const auto* k = kernel(r, is_q5k ? "vj_ds41_iq1m_dense_q5k_f32" : "vj_ds41_iq1m_dense_q8_0_f32");
            if (!k) return drain_on_err();
            ds41_iq1m_dense_abi::DenseF32Args a{};
            a.w_ptr = op.w_handle; a.x_f32 = sc.x_f32; a.y_out = sc.y_f32;
            a.rows = op.rows; a.cols = op.cols; a.m_tokens = 1; a.n_groups = ng;
            a.x_stride = ng * op.cols; a.y_stride = ng * op.rows; a.add_to_out = 0;
            a.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
            const DispatchGrid g = make_workitem_grid((op.rows + 7u) >> 3, ng);
            if (!g.valid() || !dev_.enqueue_kernel(r, *k, g.grid_x, g.grid_y, g.grid_z,
                                                   g.block_x, g.block_y, g.block_z, &a, sizeof(a), true))
                return drain_on_err();
        } else {
            const bool is_q5k = (op.ggml_type == static_cast<uint32_t>(GgmlType::Q5_K));
            const auto* k = kernel(r, is_q5k ? "vj_ds41_iq1m_dense_q5k" : "vj_ds41_iq1m_dense_q8_0");
            if (!k) return drain_on_err();
            if (!quantize_act(r, sc.x_f32, sc.x_q, sc.x_s, sc.x_sum8, 0, op.cols, ng,
                              op.cols, op.cols, op.cols / 32, op.cols / 8))
                return drain_on_err();
            ds41_iq1m_dense_abi::DenseQuantArgs a{};
            a.w_ptr = op.w_handle; a.x_q = sc.x_q; a.x_s = sc.x_s; a.x_sum8 = sc.x_sum8; a.y_out = sc.y_f32;
            a.rows = op.rows; a.cols = op.cols; a.m_tokens = 1; a.n_groups = ng;
            a.x_q_stride = ng * op.cols; a.x_s_stride = ng * (op.cols / 32);
            a.x_sum8_stride = ng * (op.cols / 8); a.y_stride = ng * op.rows; a.add_to_out = 0;
            a.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
            const DispatchGrid g = make_workitem_grid((op.rows + 7u) >> 3, ng);
            if (!g.valid() || !dev_.enqueue_kernel(r, *k, g.grid_x, g.grid_y, g.grid_z,
                                                   g.block_x, g.block_y, g.block_z, &a, sizeof(a), true))
                return drain_on_err();
        }

        if (!enqueue_memcpy_async(r, host_stage_.va + hstage_[r].y_off, sc.y_f32, y_bytes)) return drain_on_err();
        if (!dev_.submit_batch(r)) return drain_on_err();
        submitted[r] = true;
    }

    // Phase 2: ONE overlapped wait_idle per active rank + pinned host memcpy!
    for (uint32_t i = 0; i < n_ops; ++i) {
        const auto& op = ops[i];
        const uint32_t r = op.rank;
        const uint32_t ng = op.n_groups ? op.n_groups : 1u;
        const size_t y_bytes = size_t(ng) * op.rows * sizeof(float);
        if (!dev_.wait_idle(r)) return drain_on_err();
        submitted[r] = false;
        std::memcpy(op.y_out, static_cast<const uint8_t*>(host_stage_.host_ptr) + hstage_[r].y_off, y_bytes);
    }
    return true;
}

bool KfdTp3Backend::run_shared_expert(uint32_t rank,
                                      uint64_t gate_handle, uint64_t up_handle, uint64_t down_handle,
                                      uint32_t inter_slice, uint32_t hidden,
                                      float clamp, uint32_t m_tokens,
                                      const float* x_in, bool add_to_out, float* y_out) {
    if (!initialized_ || rank >= kTpWorld || dev_.drain_requested()) return false;
    const RankScratch& sc = scratch_[rank];
    if (!dev_.upload_to_vram(rank, sc.x_f32, x_in, size_t(m_tokens) * hidden * sizeof(float))) return false;
    if (add_to_out && !dev_.upload_to_vram(rank, sc.y_f32, y_out, size_t(m_tokens) * hidden * sizeof(float)))
        return false;

    if (fp32_act_ref_) {
        const auto* k_gu = kernel(rank, "vj_ds41_iq1m_dense_q5k_gu_f32");
        const auto* k_dn = kernel(rank, "vj_ds41_iq1m_dense_q5k_f32");
        if (!k_gu || !k_dn) return false;
        ds41_iq1m_dense_abi::DenseQ5kGuF32Args gu{};
        gu.gate_ptr = gate_handle;
        gu.up_ptr = up_handle;
        gu.x_f32 = sc.x_f32;
        gu.y_out = sc.ea_f32;
        gu.rows = inter_slice;
        gu.cols = hidden;
        gu.m_tokens = m_tokens;
        gu.x_stride = hidden;
        gu.y_stride = inter_slice;
        gu.clamp = clamp;
        gu.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
        const DispatchGrid g_gu = shared_gu_grid(gu);
        if (!g_gu.valid() || !dev_.enqueue_kernel(rank, *k_gu, g_gu.grid_x, g_gu.grid_y, g_gu.grid_z,
                                                  g_gu.block_x, g_gu.block_y, g_gu.block_z, &gu, sizeof(gu), true))
            return false;

        ds41_iq1m_dense_abi::DenseF32Args dn{};
        dn.w_ptr = down_handle;
        dn.x_f32 = sc.ea_f32;
        dn.y_out = sc.y_f32;
        dn.rows = hidden;
        dn.cols = inter_slice;
        dn.m_tokens = m_tokens;
        dn.n_groups = 1;
        dn.x_stride = inter_slice;
        dn.y_stride = hidden;
        dn.add_to_out = add_to_out ? 1u : 0u;
        dn.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
        const DispatchGrid g_dn = make_workitem_grid((hidden + 7u) >> 3, m_tokens);
        if (!g_dn.valid() || !dev_.enqueue_kernel(rank, *k_dn, g_dn.grid_x, g_dn.grid_y, g_dn.grid_z,
                                                  g_dn.block_x, g_dn.block_y, g_dn.block_z, &dn, sizeof(dn), true))
            return false;

        if (!dev_.submit_batch(rank) || !dev_.wait_idle(rank)) return false;
        return dev_.download_from_vram(rank, y_out, sc.y_f32, size_t(m_tokens) * hidden * sizeof(float));
    }

    const auto* k_gu = kernel(rank, "vj_ds41_iq1m_dense_q5k_gu");
    const auto* k_dn = kernel(rank, "vj_ds41_iq1m_dense_q5k");
    if (!k_gu || !k_dn) return false;

    if (!quantize_act(rank, sc.x_f32, sc.x_q, sc.x_s, sc.x_sum8, 0, hidden, m_tokens,
                      hidden, hidden, hidden / 32, hidden / 8))
        return false;

    ds41_iq1m_dense_abi::DenseQ5kGuArgs gu{};
    gu.gate_ptr = gate_handle;
    gu.up_ptr = up_handle;
    gu.x_q = sc.x_q;
    gu.x_s = sc.x_s;
    gu.x_sum8 = sc.x_sum8;
    gu.y_out = sc.ea_f32;
    gu.rows = inter_slice;
    gu.cols = hidden;
    gu.m_tokens = m_tokens;
    gu.x_q_stride = hidden;
    gu.x_s_stride = hidden / 32;
    gu.x_sum8_stride = hidden / 8;
    gu.y_stride = inter_slice;
    gu.clamp = clamp;
    gu.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
    const DispatchGrid g_gu = make_workitem_grid((inter_slice + 7u) >> 3, m_tokens);
    if (!g_gu.valid() || !dev_.enqueue_kernel(rank, *k_gu, g_gu.grid_x, g_gu.grid_y, g_gu.grid_z,
                                              g_gu.block_x, g_gu.block_y, g_gu.block_z, &gu, sizeof(gu), true))
        return false;

    if (!quantize_act(rank, sc.ea_f32, sc.ea_q, sc.ea_s, sc.ea_sum8, 0, inter_slice, m_tokens,
                      inter_slice, inter_slice, inter_slice / 32, inter_slice / 8))
        return false;

    ds41_iq1m_dense_abi::DenseQuantArgs dn{};
    dn.w_ptr = down_handle;
    dn.x_q = sc.ea_q;
    dn.x_s = sc.ea_s;
    dn.x_sum8 = sc.ea_sum8;
    dn.y_out = sc.y_f32;
    dn.rows = hidden;
    dn.cols = inter_slice;
    dn.m_tokens = m_tokens;
    dn.n_groups = 1;
    dn.x_q_stride = inter_slice;
    dn.x_s_stride = inter_slice / 32;
    dn.x_sum8_stride = inter_slice / 8;
    dn.y_stride = hidden;
    dn.add_to_out = add_to_out ? 1u : 0u;
    dn.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
    const DispatchGrid g_dn = make_workitem_grid((hidden + 7u) >> 3, m_tokens);
    if (!g_dn.valid() || !dev_.enqueue_kernel(rank, *k_dn, g_dn.grid_x, g_dn.grid_y, g_dn.grid_z,
                                              g_dn.block_x, g_dn.block_y, g_dn.block_z, &dn, sizeof(dn), true))
        return false;

    if (!dev_.submit_batch(rank) || !dev_.wait_idle(rank)) return false;
    return dev_.download_from_vram(rank, y_out, sc.y_f32, size_t(m_tokens) * hidden * sizeof(float));
}

bool KfdTp3Backend::sync_rank(uint32_t rank) {
    return rank < kTpWorld && (joined_ ? scratch_[rank].fence.drain(dev_,rank) : dev_.wait_idle(rank));
}

bool KfdTp3Backend::enqueue_memcpy_async(uint32_t rank, uint64_t dst_va, uint64_t src_va, size_t bytes) {
    if (!bytes) return true;
    const auto* k = kernel(rank, "kfd_memcpy_u32");
    if (!k || dev_.drain_requested()) return false;
    struct { uint64_t dst, src, n_u32; } ka{dst_va, src_va, (bytes + 3u) / 4u};
    const DispatchGrid g = make_workitem_grid(static_cast<uint32_t>((ka.n_u32 + 255u) / 256u), 1u);
    return g.valid() && dev_.enqueue_kernel(rank, *k, g.grid_x, g.grid_y, g.grid_z,
                                            g.block_x, g.block_y, g.block_z, &ka, sizeof(ka), true);
}

bool KfdTp3Backend::ffn_begin_hc() {
    if (!joined_ || !fp32_act_ref_ || !hc_activation_ || dev_.drain_requested()) return false;
    if (!hc_stage_.begin() || !scratch_[0].fence.begin()) return false;
    scratch_[0].ffn_x=hc_activation_;
    hc_activation_=0;
    return true;
}

bool KfdTp3Backend::ffn_begin_async(uint32_t rank, uint32_t hidden, const float* x_in) {
    if (!supports_async_ffn() || rank >= kTpWorld || hidden != hidden_ || !x_in || dev_.drain_requested())
        return false;
    const size_t bytes = size_t(hidden) * sizeof(float);
    if (joined_ && !scratch_[rank].fence.begin()) return false;
    scratch_[rank].ffn_x=scratch_[rank].x_f32;
    const RankScratch& sc = scratch_[rank];
    uint64_t src=host_stage_.va+hstage_[rank].x_off;
    if (reuse_stage_ && flow_.direct()) {
        if (flow_.attention || !hc_stage_.take(rank,x_in,src)) return false;
        // Match HC's SYSTEM completion on rank zero. No CPU writes to
        // this span until all three direct producers have retired.
        dev_.set_dispatch_fences(kfd::kFenceScopeSystem,kfd::kFenceScopeAgent);
        bool queued=enqueue_memcpy_async(rank,sc.x_f32,src,bytes);
        dev_.set_dispatch_fences(kfd::kFenceScopeAgent,kfd::kFenceScopeAgent);
        if (!queued) return false;
    } else {
        auto* hp = static_cast<uint8_t*>(host_stage_.host_ptr) + hstage_[rank].x_off;
        std::memcpy(hp,x_in,bytes);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (!enqueue_memcpy_async(rank,sc.x_f32,src,bytes)) return false;
    }
    if (!fp32_act_ref_) {
        // Quantize x_in ONCE for shared expert + resident routed + cold routed on this rank!
        if (!quantize_act(rank, sc.x_f32, sc.x_q, sc.x_s, sc.x_sum8, 0, hidden, 1,
                          hidden, hidden, hidden / 32, hidden / 8))
            return false;
    }
    return true;
}

bool KfdTp3Backend::ffn_enqueue_shared(uint32_t rank,
                                       uint64_t gate_handle, uint64_t up_handle, uint64_t down_handle,
                                       uint32_t inter_slice, uint32_t hidden, float clamp) {
    if (!supports_async_ffn() || rank >= kTpWorld || hidden != hidden_ || dev_.drain_requested()) return false;
    const RankScratch& sc = scratch_[rank];
    if (fp32_act_ref_) {
        const auto* k_gu = kernel(rank, "vj_ds41_iq1m_dense_q5k_gu_f32");
        const auto* k_dn = kernel(rank, "vj_ds41_iq1m_dense_q5k_f32");
        if (!k_gu || !k_dn) return false;
        ds41_iq1m_dense_abi::DenseQ5kGuF32Args gu{};
        gu.gate_ptr = gate_handle; gu.up_ptr = up_handle;
        if (!ffn_stamp(rank,nullptr)) return false;
        gu.x_f32 = sc.ffn_x; gu.y_out = sc.ea_f32;
        gu.rows = inter_slice; gu.cols = hidden; gu.m_tokens = 1;
        gu.x_stride = hidden; gu.y_stride = inter_slice; gu.clamp = clamp;
        gu.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
        const DispatchGrid g_gu = shared_gu_grid(gu);
        if (!g_gu.valid() || !dev_.enqueue_kernel(rank, *k_gu, g_gu.grid_x, g_gu.grid_y, g_gu.grid_z,
                                                  g_gu.block_x, g_gu.block_y, g_gu.block_z, &gu, sizeof(gu), true))
            return false;

        ds41_iq1m_dense_abi::DenseF32Args dn{};
        if (!ffn_stamp(rank,"shared_gu")) return false;
        dn.w_ptr = down_handle; dn.x_f32 = sc.ea_f32; dn.y_out = sc.y_f32;
        dn.rows = hidden; dn.cols = inter_slice; dn.m_tokens = 1; dn.n_groups = 1;
        dn.x_stride = inter_slice; dn.y_stride = hidden; dn.add_to_out = 0u;
        dn.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
        const DispatchGrid g_dn = make_workitem_grid((hidden + 7u) >> 3, 1u);
        return g_dn.valid() && dev_.enqueue_kernel(rank, *k_dn, g_dn.grid_x, g_dn.grid_y, g_dn.grid_z,
                                                   g_dn.block_x, g_dn.block_y, g_dn.block_z, &dn, sizeof(dn), true) &&
               ffn_stamp(rank,"shared_down");
    }

    const auto* k_gu = kernel(rank, "vj_ds41_iq1m_dense_q5k_gu");
    const auto* k_dn = kernel(rank, "vj_ds41_iq1m_dense_q5k");
    if (!k_gu || !k_dn) return false;
    ds41_iq1m_dense_abi::DenseQ5kGuArgs gu{};
    gu.gate_ptr = gate_handle; gu.up_ptr = up_handle;
    gu.x_q = sc.x_q; gu.x_s = sc.x_s; gu.x_sum8 = sc.x_sum8; gu.y_out = sc.ea_f32;
    gu.rows = inter_slice; gu.cols = hidden; gu.m_tokens = 1;
    gu.x_q_stride = hidden; gu.x_s_stride = hidden / 32; gu.x_sum8_stride = hidden / 8;
    gu.y_stride = inter_slice; gu.clamp = clamp;
    gu.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
    const DispatchGrid g_gu = make_workitem_grid((inter_slice + 7u) >> 3, 1u);
    if (!g_gu.valid() || !dev_.enqueue_kernel(rank, *k_gu, g_gu.grid_x, g_gu.grid_y, g_gu.grid_z,
                                              g_gu.block_x, g_gu.block_y, g_gu.block_z, &gu, sizeof(gu), true))
        return false;

    if (!quantize_act(rank, sc.ea_f32, sc.ea_q, sc.ea_s, sc.ea_sum8, 0, inter_slice, 1,
                      inter_slice, inter_slice, inter_slice / 32, inter_slice / 8))
        return false;

    ds41_iq1m_dense_abi::DenseQuantArgs dn{};
    dn.w_ptr = down_handle; dn.x_q = sc.ea_q; dn.x_s = sc.ea_s; dn.x_sum8 = sc.ea_sum8; dn.y_out = sc.y_f32;
    dn.rows = hidden; dn.cols = inter_slice; dn.m_tokens = 1; dn.n_groups = 1;
    dn.x_q_stride = inter_slice; dn.x_s_stride = inter_slice / 32; dn.x_sum8_stride = inter_slice / 8;
    dn.y_stride = hidden; dn.add_to_out = 0u;
    dn.abi = ds41_iq1m_dense_abi::kDenseAbiMagic;
    const DispatchGrid g_dn = make_workitem_grid((hidden + 7u) >> 3, 1u);
    return g_dn.valid() && dev_.enqueue_kernel(rank, *k_dn, g_dn.grid_x, g_dn.grid_y, g_dn.grid_z,
                                               g_dn.block_x, g_dn.block_y, g_dn.block_z, &dn, sizeof(dn), true);
}

bool KfdTp3Backend::ffn_enqueue_routed_m1(uint32_t rank, uint32_t /*layer*/, const LayerPlan& lp,
                                          const std::vector<ds41_iq1m_abi::IqSlotDesc>& slots,
                                          bool add_to_out, bool is_cold_phase) {
    if (!supports_async_ffn() || rank >= kTpWorld || slots.empty() || slots.size() > 6 || dev_.drain_requested())
        return false;
    const RankScratch& sc = scratch_[rank];
    const uint64_t hoff = is_cold_phase ? hstage_[rank].cold_slots_off : hstage_[rank].res_slots_off;
    const uint64_t dst_slots_va = is_cold_phase ? sc.cold_slots_va : sc.slots_va;
    const size_t sbytes = slots.size() * sizeof(ds41_iq1m_abi::IqSlotDesc);
    std::memcpy(static_cast<uint8_t*>(host_stage_.host_ptr) + hoff, slots.data(), sbytes);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (!ffn_stamp(rank,nullptr) || !enqueue_memcpy_async(rank, dst_slots_va, host_stage_.va + hoff, sbytes) ||
        !ffn_stamp(rank,is_cold_phase?"cold_slots":"hot_slots")) return false;

    uint32_t max_inter = 0;
    for (const auto& s : slots) max_inter = std::max(max_inter, s.inter);

    if (fp32_act_ref_) {
        const auto* k_gu = kernel(rank, lp.gu_m1_f32_symbol);
        const auto* k_dn = kernel(rank, lp.down_m1_f32_symbol);
        if (!k_gu || !k_dn) return false;
        ds41_iq1m_abi::IqGuM1F32Args gu{};
        gu.slots_ptr = dst_slots_va; gu.x_f32 = sc.ffn_x; gu.ea_out = sc.ea_f32;
        gu.hidden = lp.hidden; gu.n_slots = static_cast<uint32_t>(slots.size());
        gu.ea_stride_elems = ds41_iq1m_abi::kMaxInterShard; gu.clamp = lp.swiglu_clamp_exp;
        gu.abi = ds41_iq1m_abi::kAbiMagic;
        const DispatchGrid g_gu = make_workitem_grid((max_inter + 7u) >> 3, gu.n_slots);
        if (!g_gu.valid() || !dev_.enqueue_kernel(rank, *k_gu, g_gu.grid_x, g_gu.grid_y, g_gu.grid_z,
                                                  g_gu.block_x, g_gu.block_y, g_gu.block_z, &gu, sizeof(gu), true))
            return false;

        ds41_iq1m_abi::IqDownM1F32Args dn{};
        if (!ffn_stamp(rank,is_cold_phase?"cold_gu":"hot_gu")) return false;
        dn.slots_ptr = dst_slots_va; dn.ea_f32 = sc.ea_f32; dn.y_out = sc.y_f32;
        dn.hidden = lp.hidden; dn.n_slots = gu.n_slots; dn.add_to_out = add_to_out ? 1u : 0u;
        dn.ea_stride_elems = ds41_iq1m_abi::kMaxInterShard;
        dn.abi = ds41_iq1m_abi::kAbiMagic;
        const DispatchGrid g_dn = make_workitem_grid((lp.hidden + 7u) >> 3, 1u);
        return g_dn.valid() && dev_.enqueue_kernel(rank, *k_dn, g_dn.grid_x, g_dn.grid_y, g_dn.grid_z,
                                                   g_dn.block_x, g_dn.block_y, g_dn.block_z, &dn, sizeof(dn), true) &&
               ffn_stamp(rank,is_cold_phase?"cold_down":"hot_down");
    }

    const auto* k_gu = kernel(rank, lp.gu_m1_symbol);
    const auto* k_dn = kernel(rank, lp.down_m1_symbol);
    if (!k_gu || !k_dn) return false;
    ds41_iq1m_abi::IqGuM1Args gu{};
    gu.slots_ptr = dst_slots_va; gu.x_q = sc.x_q; gu.x_s = sc.x_s; gu.x_sum8 = sc.x_sum8; gu.ea_out = sc.ea_f32;
    gu.hidden = lp.hidden; gu.n_slots = static_cast<uint32_t>(slots.size());
    gu.ea_stride_elems = ds41_iq1m_abi::kMaxInterShard; gu.clamp = lp.swiglu_clamp_exp;
    gu.abi = ds41_iq1m_abi::kAbiMagic;
    const DispatchGrid g_gu = make_workitem_grid((max_inter + 7u) >> 3, gu.n_slots);
    if (!g_gu.valid() || !dev_.enqueue_kernel(rank, *k_gu, g_gu.grid_x, g_gu.grid_y, g_gu.grid_z,
                                              g_gu.block_x, g_gu.block_y, g_gu.block_z, &gu, sizeof(gu), true))
        return false;

    if (!quantize_act(rank, sc.ea_f32, sc.ea_q, sc.ea_s, sc.ea_sum8, dst_slots_va, 0, gu.n_slots,
                      ds41_iq1m_abi::kMaxInterShard, ds41_iq1m_abi::kActQStrideInter,
                      ds41_iq1m_abi::kActSStrideInter, ds41_iq1m_abi::kActSum8StrideInter))
        return false;

    ds41_iq1m_abi::IqDownM1Args dn{};
    dn.slots_ptr = dst_slots_va; dn.ea_q = sc.ea_q; dn.ea_s = sc.ea_s; dn.ea_sum8 = sc.ea_sum8; dn.y_out = sc.y_f32;
    dn.hidden = lp.hidden; dn.n_slots = gu.n_slots; dn.add_to_out = add_to_out ? 1u : 0u;
    dn.q_stride_bytes = ds41_iq1m_abi::kActQStrideInter;
    dn.s_stride_elems = ds41_iq1m_abi::kActSStrideInter;
    dn.sum8_stride_elems = ds41_iq1m_abi::kActSum8StrideInter;
    dn.abi = ds41_iq1m_abi::kAbiMagic;
    const DispatchGrid g_dn = make_workitem_grid((lp.hidden + 7u) >> 3, 1u);
    return g_dn.valid() && dev_.enqueue_kernel(rank, *k_dn, g_dn.grid_x, g_dn.grid_y, g_dn.grid_z,
                                               g_dn.block_x, g_dn.block_y, g_dn.block_z, &dn, sizeof(dn), true);
}

bool KfdTp3Backend::ffn_enqueue_download(uint32_t rank, uint32_t hidden) {
    if (!supports_async_ffn() || rank >= kTpWorld || hidden != hidden_) return false;
    if (peer_post() && (flow_.attention || (ready_mask_&(1u<<rank)))) return false;
    return send_row(rank,scratch_[rank].y_f32,host_stage_.va+hstage_[rank].y_off,size_t(hidden)*sizeof(float)) &&
           ffn_stamp(rank,"ffn_return") &&
           (!joined_ || scratch_[rank].fence.download());
}

bool KfdTp3Backend::ffn_submit_async(uint32_t rank) {
    if (rank >= kTpWorld || dev_.drain_requested()) return false;
    if (joined_) return scratch_[rank].fence.submit(dev_,rank);
    dev_.ring_doorbell(rank);
    return true;
}

bool KfdTp3Backend::ffn_wait_read(uint32_t rank, uint32_t hidden, float* y_out) {
    if (!supports_async_ffn() || rank >= kTpWorld || hidden != hidden_ || !y_out) return false;
    if (joined_) {
        if (!scratch_[rank].fence.read(dev_,rank)) return false;
    } else if (!dev_.submit_batch(rank) || !dev_.wait_idle(rank)) return false;
    if (flow_.push) ready_mask_|=1u<<rank;
    if (!flow_.direct()) std::memcpy(y_out, static_cast<const uint8_t*>(host_stage_.host_ptr) + hstage_[rank].y_off,
                                     size_t(hidden) * sizeof(float));
    return true;
}

} // namespace vegajet::ds41_iq1m
