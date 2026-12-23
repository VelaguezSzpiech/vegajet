// SPDX-License-Identifier: AGPL-3.0-only
// 3x MI50 (gfx906) KFD ComputeBackend for DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M.
// Connects Ds41Iq1mEngine to vegajet::kfd::Device, our 25 gated .hsaco objects, and
// vegajet::ram::Registered host arena + ram::Links<ram::Sdma> + ram::Cache.
#pragma once
#include "ds41_iq1m_ffn_fence.hpp"
#include "ds41_iq1m_hc_carry.hpp"
#include "ds41_iq1m_mri.hpp"

#include "core/ds41_iq1m_runtime.hpp"
#include "core/ds41_iq1m_index.hpp"
#include "core/kfd_device.hpp"
#include "core/offload/ram_kfd.hpp"
#include "core/vj_preflight_guards.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::ds41_iq1m {

// Device::enqueue_kernel takes HSA WORK-ITEM counts (grid_x = workgroups_x * block_x), NOT workgroup counts.
inline constexpr uint32_t kDs41BlockX = 256u;

struct DispatchGrid {
    uint32_t grid_x = 0;
    uint32_t grid_y = 1;
    uint32_t grid_z = 1;
    uint32_t block_x = kDs41BlockX;
    uint32_t block_y = 1;
    uint32_t block_z = 1;

    bool valid() const {
        return preflight_guards::check_workitem_grid(grid_x, grid_y, grid_z, block_x, block_y, block_z).ok;
    }
};

inline constexpr DispatchGrid make_workitem_grid(uint32_t wgs_x, uint32_t wgs_y = 1u, uint32_t block_x = kDs41BlockX) {
    return DispatchGrid{wgs_x * block_x, wgs_y, 1u, block_x, 1u, 1u};
}

class KfdTp3Backend final : public ComputeBackend {
    // Exclusive access at drained sequence boundaries only.
    friend struct PrefillKfd;
public:
    KfdTp3Backend(kfd::Device& dev, ram::Registered* cold_arena = nullptr);
    ~KfdTp3Backend() override;
    KfdTp3Backend(const KfdTp3Backend&) = delete;
    KfdTp3Backend& operator=(const KfdTp3Backend&) = delete;

    // Loads all 33 DS4.1 IQ1_M .hsaco code objects (38 symbols: Q8-fast + exact FP32-ref) onto all 3 GPUs.
    bool init(const std::string& hsaco_dir, uint32_t hidden, std::string* err = nullptr);
    void shutdown();

    // UPDATE 13 Item B: toggle exact FP32-activation reference path (default ON until card KLD/top-1 approves Q8).
    void set_fp32_act_ref(bool enable) { fp32_act_ref_ = enable; }
    bool fp32_act_ref() const { return fp32_act_ref_; }

    // Allocates `slots_per_rank` VRAM cold cache slots per rank (sized to `slot_bytes_per_rank[r]`)
    // for passing directly into vegajet::ram::Cache(links, slots, {14.06, 7.16, 14.07})!
    bool alloc_cold_vram_slots(const uint64_t slot_bytes_per_rank[kTpWorld], uint32_t slots_per_rank,
                               std::vector<ram::Slot>& out_slots, std::string* err = nullptr);

    uint64_t upload_dense(uint32_t rank, const void* src, size_t bytes) override;
    void* upload_resident_expert(uint32_t rank, const void* src, size_t bytes) override;
    void* alloc_cold_host(size_t bytes) override;

    bool run_routed_m1(uint32_t rank, uint32_t layer, const LayerPlan& lp,
                       const float* x_in,
                       const std::vector<ds41_iq1m_abi::IqSlotDesc>& slots,
                       bool add_to_out, float* y_out) override;

    // Direct IqPhase M=1 entry point (zero LayerPlan boilerplate; binds directly to core/offload/ram_iq.hpp).
    bool run_routed_phase_m1(uint32_t rank, uint32_t gu_type, uint32_t down_type,
                             float swiglu_clamp, const float* x_in,
                             const ds41_iq1m_abi::IqSlotDesc* slots, uint32_t n_slots,
                             bool add_to_out, float* y_out);

    bool run_routed_batch(uint32_t rank, uint32_t layer, const LayerPlan& lp,
                          uint32_t m_tokens, const float* x_in,
                          const std::vector<ds41_iq1m_abi::IqBatchTask>& tasks,
                          bool add_to_out, float* y_out) override;

    bool run_dense_gemv(uint32_t rank, uint32_t ggml_type,
                        uint64_t w_handle, uint32_t rows, uint32_t cols,
                        uint32_t m_tokens, const float* x_in,
                        bool add_to_out, float* y_out) override;

    // Parallel 3-GPU grouped/ungrouped dense GEMV (proofs/ds41_iq1m_tp3_parallel_dense).
    bool run_dense_tp3_parallel(const Tp3DenseOp* ops, uint32_t n_ops) override;

    bool run_shared_expert(uint32_t rank,
                           uint64_t gate_handle, uint64_t up_handle, uint64_t down_handle,
                           uint32_t inter_slice, uint32_t hidden,
                           float clamp, uint32_t m_tokens,
                           const float* x_in, bool add_to_out, float* y_out) override;

    bool sync_rank(uint32_t rank) override;
    bool enable_csa(const std::string& dir,CsaMode mode,std::string* err);
    CsaMode csa_mode() const override { return mode_; }
    bool enable_csa_planes() {
        return split_csa_=mode_!=CsaMode::host && hidden_==5120 && !kv_cursor_;
    }
    bool attention(const CsaFrame&) override;
    bool enable_hc(const std::string& dir,CsaMode mode,std::string* err);
    CsaMode hc_mode() const override { return hc_mode_; }
    bool hc_pre(const HcSite&) override;
    bool enable_index(const std::string&,CsaMode,const std::array<uint64_t,4>&,std::string*,
                      const IndexState::Replicas* peers=nullptr);
    bool enable_compact(const std::string&,std::string*,bool direct_list=false);
    bool enable_radix(const std::string&,std::string*);
    // Diagnostic only, after an uncompressed layer-20 select.
    bool read_index_image(unsigned n,float* score,uint8_t* mask);
    CsaMode index_mode() const override { return index_mode_; }
    using KvPlanes=std::array<std::array<uint64_t,4>,3>;
    bool enable_kv(const KvPlanes& planes);
    bool enable_chain(const std::string& dir,std::string* err);
    CsaMode chain_mode() const override { return chained_?mode_:CsaMode::host; }
    void reset_index() override { index_.reset(); kv_cursor_=0; }
    bool publish_keys(unsigned,unsigned,unsigned,const uint8_t*) override;
    bool select_keys(unsigned,unsigned,const float*,const float*,int32_t*) override;

    // Parallel 3-GPU async FFN pipeline (proofs/ds41_iq1m_tp3_parallel_ffn).
    bool start_mri();
    bool finish_mri(std::ostream&,unsigned pos);
    bool enable_peer_post(const std::string& dir,std::string* err,bool resident_carry=false);
    bool peer_post() const override { return mail_.handle!=0; }
    bool enable_hc_stage() {
        return reuse_stage_=peer_post() && inputs_ && joined_ && !kv_cursor_;
    }
    bool enable_input_chain() {
        return inputs_=chained_ && fp32_act_ref_ && hc_mode_!=CsaMode::host;
    }
    bool input_chain() const override { return inputs_; }
    bool enable_prepare(const std::string& dir,std::string* err);
    bool prepare_window() const override { return prepare_; }
    bool enable_ffn_chain() {
        return joined_=chained_ && fp32_act_ref_ && hc_mode_!=CsaMode::host && supports_async_ffn();
    }
    bool ffn_chain() const override { return joined_; }
    bool ffn_begin_hc() override;
    bool supports_async_ffn() const override { return initialized_ && host_stage_.handle != 0; }
    bool ffn_begin_async(uint32_t rank, uint32_t hidden, const float* x_in) override;
    bool ffn_enqueue_shared(uint32_t rank,
                            uint64_t gate_handle, uint64_t up_handle, uint64_t down_handle,
                            uint32_t inter_slice, uint32_t hidden, float clamp) override;
    bool ffn_enqueue_routed_m1(uint32_t rank, uint32_t layer, const LayerPlan& lp,
                               const std::vector<ds41_iq1m_abi::IqSlotDesc>& slots,
                               bool add_to_out, bool is_cold_phase) override;
    bool ffn_enqueue_download(uint32_t rank, uint32_t hidden) override;
    bool ffn_submit_async(uint32_t rank) override;
    bool ffn_wait_read(uint32_t rank, uint32_t hidden, float* y_out) override;

private:
    struct RankScratch {
        kfd::KfdBuffer buf{};
        FfnFence fence;
        uint64_t ffn_x = 0;         // set afresh by each async FFN begin
        uint64_t x_f32 = 0;         // 6 * hidden * 4
        uint64_t x_q = 0;           // 6 * hidden
        uint64_t x_s = 0;           // 6 * (hidden/32) * 4
        uint64_t x_sum8 = 0;        // 6 * (hidden/8) * 2
        uint64_t ea_f32 = 0;        // 36 * 1024 * 4
        uint64_t ea_q = 0;          // 36 * 1024
        uint64_t ea_s = 0;          // 36 * 32 * 4
        uint64_t ea_sum8 = 0;       // 36 * 128 * 2
        uint64_t ed_f32 = 0;        // 36 * hidden * 4
        uint64_t y_f32 = 0;         // 6 * max(hidden, 65536) * 4
        uint64_t slots_va = 0;      // 6 * sizeof(IqSlotDesc) (resident phase)
        uint64_t cold_slots_va = 0; // 6 * sizeof(IqSlotDesc) (disjoint cold phase)
        uint64_t tasks_va = 0;      // 36 * sizeof(IqBatchTask)
    };

    struct HostStageRank {
        uint64_t x_off = 0;
        uint64_t res_slots_off = 0;
        uint64_t cold_slots_off = 0;
        uint64_t y_off = 0;
    };

    const kfd::LoadedKernel* kernel(uint32_t rank, const std::string& name) const;
    bool enqueue_memcpy_async(uint32_t rank, uint64_t dst_va, uint64_t src_va, size_t bytes);
    bool quantize_act(uint32_t rank, uint64_t src_va, uint64_t dst_q, uint64_t dst_s, uint64_t dst_sum8,
                      uint64_t slots_va, uint32_t k_uniform, uint32_t n_rows,
                      uint32_t src_stride, uint32_t q_stride, uint32_t s_stride, uint32_t sum8_stride);

    kfd::Device& dev_;
    ram::Registered* cold_arena_ = nullptr;
    uint32_t hidden_ = 5120;
    CsaMode mode_=CsaMode::host, hc_mode_=CsaMode::host, index_mode_=CsaMode::host;
    IndexState index_{};
    bool radix_=false, direct_list_=false;
    bool enqueue_radix(const IndexState::Select& b);
    bool split_score(unsigned layer,const IndexState::Score&,uint64_t stage);
    uint64_t scores_=0,kv_cursor_=0;
    bool split_csa_=false;
    KvPlanes kv_{};
    bool chained_=false,joined_=false,inputs_=false;
    uint64_t hc_activation_=0;
    bool reuse_stage_=false;
    HcStage hc_stage_{};
    kfd::KfdBuffer mail_{},streams_{},mirror_{},mirror_mail_{};
    HcMirror mirror_state_{};
    bool stripe_=false, balance_=false;
    static constexpr uint64_t mirror_site_bytes=24*81920+8192;
    std::array<uint64_t,80> replica_source_{};
    struct Profile {
        kfd::KfdBuffer buf{};
        const kfd::LoadedKernel* clock=nullptr;
        IqMri trace;
    } profiles_[3];
    bool tracing_=false;
    bool stamp(unsigned rank,unsigned layer,const char* tag);
    bool ffn_stamp(unsigned rank,const char* tag) {
        return !tracing_ || stamp(rank,(kv_cursor_+39)%40,tag);
    }
    PostFlow flow_{};
    bool resident_carry_=false,prepare_=false;
    unsigned ready_mask_=0;
    bool send_row(unsigned r,uint64_t src,uint64_t stage,size_t n);
    std::array<uint64_t,3> rings_{};
    RankScratch scratch_[kTpWorld];
    kfd::KfdBuffer host_stage_{};
    HostStageRank hstage_[kTpWorld];
    std::vector<kfd::KfdBuffer> owned_vram_;
    bool fp32_act_ref_ = true; // UPDATE 13 Item B: exact FP32-ref default until card KLD/top-1 comparison
    bool initialized_ = false;
};

} // namespace vegajet::ds41_iq1m
