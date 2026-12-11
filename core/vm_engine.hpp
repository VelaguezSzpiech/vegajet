// SPDX-License-Identifier: AGPL-3.0-only
// The universal VM engine: the token path behind universal::open_executor for every admitted model, driving the
// vj_universal_vm.hip super-kernels through a Backend.
//
// Setup (once per replica, every rank):
//   1. arena: the rank's VRAM arena (KfdArena, 512 MiB BOs); hot-tensor clustering (core/hot_cluster) puts every
//      always-read tensor of the rank's shard into the first 5 x 512 MiB BOs through enable_tiers(); the rest is
//      bump-allocated in the COLD tier. TP=n row-splits every projection, so each rank holds 1/n of each.
//   2. programs: vmplan::build_token_plan(description, expert format, tp) is packed into VjVmOpDesc programs, one
//      per launch, in the arena: GEMV ops bound to the layer's weight VAs in tensor order with the shared activation
//      ping-pong buffers, GridBarrier ops to a per-launch counter, ArTile ops to an ArTileDesc. Kernargs
//      {program, num_ops, cache_policy, status} are written once; the per-token inputs live in a small IO block.
//   3. AllReduce (TP > 1): every rank allocates its receive buffer and flag array; each ArTileDesc carries the
//      peer VAs of all ranks (the backend maps every rank's buffers into every other rank's VA space: PEER_BAR_P2P
//      on the rig) and its own rank index, so the reduction order is card 0 + card 1 + ... on every card.
// Per token: write {token, position} into the IO block of every rank, submit the whole token plan on every rank
// as ONE single-submit AQL token (core/vm_aql.hpp: barrier-bit dispatches + one completion barrier, one
// doorbell), wait, read the greedy token id from rank 0's IO block. DP = N runs N independent replicas; requests
// are spread across them.
//
// Backends: KfdBackend (core/kfd_device, real /dev/kfd; refuses unless the binary was built with the GPU runtime
// AND VJ_ALLOW_GPU=1 is exported, so ctest can never touch the device) and MockBackend (host memory, the same AQL
// packet writer against a host ring; tests drive the full engine with it). What the mock cannot check is GPU
// numerics: kernel outputs come from a host callback.
#pragma once

#include "core/vm_plan_audit.hpp"

#include "core/kfd_device.hpp"
#include "core/spec_discovery.hpp"
#include "core/spec_tree.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_aql.hpp"
#include "core/vm_layer_program.hpp"
#include "core/vm_lower_qwen4exp.hpp"
#include "core/vm_weight_upload.hpp"
#include "core/vm_xray_shape.hpp"
#include "ops/kernels/vj_vm_ar.hpp"
#include "ops/kernels/vj_vm_desc.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <thread>
#include <vector>

namespace vegajet::vmengine {

struct BatchDispatch {
    uint64_t kernel_object = 0;
    uint32_t grid_x = 1, grid_y = 1, grid_z = 1;
    uint32_t wg_x = 256, wg_y = 1, wg_z = 1;
    uint8_t kernarg[128] = {};
    uint32_t kernarg_bytes = 0;
    bool barrier = true;
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual std::string name() const = 0;
    virtual uint32_t ranks() const = 0;
    virtual kfd::KfdArena& arena(uint32_t rank) = 0;
    virtual bool upload(uint32_t rank, uint64_t va, const void* src, size_t bytes, std::string* why) = 0;
    virtual bool download(uint32_t rank, void* dst, uint64_t va, size_t bytes, std::string* why) = 0;
    virtual bool kernel(uint32_t rank, const std::string& name, uint64_t* kernel_object, std::string* why) = 0;
    // Makes [va, va + bytes) owned by `owner` addressable from every other rank of this backend (same VA).
    virtual bool share(uint32_t owner, uint64_t va, uint64_t bytes, std::string* why) = 0;
    // AllReduce receive buffer and flag array of `rank`, already addressable from every rank at the same VA and
    // coherent for cross-GPU polling. false = the backend has none (the engine then allocates in the arena + share()).
    virtual bool peer_buffers(uint32_t rank, uint64_t rx_bytes, uint64_t flag_bytes, uint64_t* rx, uint64_t* flag) {
        (void)rank, (void)rx_bytes, (void)flag_bytes, (void)rx, (void)flag;
        return false;
    }
    // kernargs: the launches' kernarg bytes (kKernargBytes each, same as uploaded at the launches' kernarg VAs).
    virtual bool submit_token(uint32_t rank, const std::vector<kfd::TokenLaunch>& launches,
                              const std::vector<uint8_t>& kernargs, std::string* why) = 0;
    // Batched M>1 dispatch submission (1 doorbell for all dispatches in the batch; vj_vm_gemm.hsaco kernels).
    virtual bool submit_batch_dispatches(uint32_t rank, const std::vector<BatchDispatch>& dispatches, std::string* why) {
        (void)rank; (void)dispatches; (void)why;
        return false;
    }
    virtual bool wait(uint32_t rank, std::string* why) = 0;
    // PCI BDF of `rank` (e.g. "dddd:bb:dd.f") for hw_profile.json bandwidth-weighted TP sharding; empty on mocks.
    virtual std::string rank_bdf(uint32_t rank) const { (void)rank; return {}; }
    virtual double xray_ticks_per_us(uint32_t rank) const { (void)rank; return 0.0; }
    // True when submitted programs really execute (GPU, CPU interpreter): the engine then gathers the embedding row
    // and reads the head's logits per token. The bookkeeping mock does not compute and keeps the IoBlock path.
    virtual bool computes() const { return true; }
    // Judge warm A/B: point every kernel this backend resolved at the same-named kernel of the code objects in `dir`
    // (host state, weights and kernargs untouched). Only valid when host code is identical between the arms.
    virtual bool reset_peer_state() { return false; }
    virtual void track_load_dispatches() {}  // call before the model loads when swap_code will be used
    virtual void mark_dispatch_epoch() {}    // warm A/B: call before every sweep run (core/kfd_swap_guard.hpp)
    virtual bool swap_code(const std::string& dir, std::vector<std::string>* swapped, std::string* why) {
        (void)dir;
        (void)swapped;
        if (why) *why = "this backend cannot swap code objects";
        return false;
    }
};

// The token path's IO block (one per rank, 64 B).
struct alignas(16) IoBlock {
    int32_t token = 0;      // input token id
    uint32_t position = 0;  // its position
    int32_t next = -1;      // greedy next token (written by the head launch)
    uint32_t status = 0;    // kernel status bits (1: unknown descriptor, 2: AllReduce timeout)
    uint32_t reserved[12] = {};
};
static_assert(sizeof(IoBlock) == 64, "IO block ABI");

struct Options {
    uint32_t tp = 1;                     // ranks per replica (1..4)
    uint32_t dp = 1;                     // replicas
    uint32_t workgroups = 240;           // one per CU of a 60-CU MI50, 4 waves each (<= 64 VGPR)
    std::vector<double> tp_weights;      // per-rank share of each split (measured bandwidth); empty = equal
    uint32_t hot_chunks = 5;             // hot-tensor BOs at the bottom of the arena
    uint32_t cache_policy = 0;           // launch-level glc/slc default
    int32_t eos = -1;                    // stop token (-1: none)
    std::vector<int32_t> stop;           // further end-of-generation tokens (Tokenizer::eog), e.g. a chat turn's eot
    bool upload_weights = true;          // stream every tensor's device image into its arena VA at setup
    uint32_t ctx = 4096;                 // context tokens the per-sequence state (KV / latent / indexer) is sized for
    uint32_t max_batch_slots = 1;        // concurrent continuous-batch sequence slots per replica (1..11)
    std::string draft_path;              // optional companion draft GGUF (DFlash2 / DFly2)
    spec::SpecPlan spec_plan;            // metadata-driven speculative plan (from spec::discover_speculation)
    std::function<std::vector<int32_t>(const serve::GenerateRequest&)> tokenize;  // required
    std::function<std::string(int32_t)> detokenize;                               // required
};

struct WeightRec {
    std::string name;
    int32_t layer = -1;
    uint64_t va = 0, bytes = 0;      // allocation
    uint64_t image_bytes = 0;        // uploaded device image (<= bytes)
    uint64_t scale_va = 0;           // plane 1 (scales / dm), 0 if single-plane
    uint64_t rows = 0, cols = 0;     // this rank's GEMV geometry (cols = the K slice of a K-split projection)
    uint64_t full_cols = 0;          // the tensor's ne[0] (the blueprint shape)
    uint64_t col0 = 0;               // first input column this rank holds (K-split), else 0
    uint64_t row0 = 0;               // first output row (per expert) this rank holds
    uint8_t split = 0;               // vmsplit::Mode: 0 replicated, 1 output rows, 2 input columns (K)
    bool hot = false;
    // routed experts: the image holds every expert's slab plane by plane; bytes of one slab in plane 0 / plane 1
    uint32_t experts = 1;
    uint64_t expert_w_stride = 0, expert_s_stride = 0;
    // VJ_IQ_PACKED projections: the GGML disk type and the scale / sign / index planes (expert 0's slab of each),
    // with the bytes of one expert slab per plane (GemvIqPacked, IqGemvDesc / VjExpertIqGemvDesc)
    uint32_t disk_type = 0;
    bool iq = false;
    uint64_t iq_plane[3] = {0, 0, 0}, iq_stride[3] = {0, 0, 0};
};

struct RankState {
    uint64_t io = 0, act = 0, rx = 0, rx_bytes = 0, flag = 0, programs = 0, kernargs = 0;
    uint64_t argmax_pair_va = 0, argmax_flag_va = 0;  // BAR0 tail slots for 8-byte tropical argmax semiring
    uint64_t mtp_head_desc_va = 0, mtp_head_hcq_va = 0, mtp_head_hcs_va = 0, mtp_head_bar_va = 0;
    uint32_t mtp_head_sense = 0;
    // step 2 value arena (core/vm_dataflow.hpp): the token stream $x, the residual $res, the head's logits
    uint64_t values = 0, values_bytes = 0, x_va = 0, res_va = 0, logits_va = 0;
    // gated hyper-connection plans (core/vm_lower_qwen4exp.hpp): the hc-wide streams $hc and the PLE rows $pe
    uint64_t hc_va = 0, pe_va = 0;
    uint64_t bar = 0, bar_bytes = 0;  // grid barrier slots (kBarrierSlotBytes each), zeroed on sequence reset
    uint32_t bar_sense = 0;           // alternating barrier sense (1 <-> 2) avoids per-token bar zeroing upload
    bool bar_primed = false;          // the arena sense was zeroed once; later resets must NOT re-zero it (see reset_sequence)
    bool has_device_argmax = false;   // true when head launch runs ReduceArgmax into IoBlock::next
    bool has_device_tropical_argmax = false;  // true when straight LM head reduces 8-byte ArgmaxPair over BAR0
    bool head_sharded = false;        // true when output.weight is row-sharded across TP ranks
    uint64_t head_row0 = 0;           // global vocab row offset of this rank's LM-head shard
    std::vector<vmar::ArTileDesc> ar_host;  // AllReduce tile descriptors (epoch rewritten per token)
    uint64_t ar_va = 0;
    uint32_t epoch = 0;
    uint32_t logits_n = 0;
    uint64_t weight_bytes = 0, hot_bytes = 0, uploaded_bytes = 0, upload_chunks = 0;
    std::vector<WeightRec> weights;  // in artifact tensor order (bookkeeping only; binding is by name)
    uint32_t bound_gemvs = 0;        // GEMV descriptors resolved by canonical name
    // Per-sequence device regions, zeroed at position 0 of every request (warm --sweep runs and serve requests
    // start from the same state as a fresh process). KV / recurrent state join this list when they are allocated.
    std::vector<std::pair<uint64_t, uint64_t>> seq_regions;        // (va, single_slot_bytes)
    std::vector<std::pair<uint64_t, uint64_t>> recurrent_regions;  // GDN / PLE recurrent state only (LumoTree rollback)
    std::map<uint64_t, uint64_t> slot_stride_bytes;                // base_va -> single-slot byte stride when max_batch_slots > 1
    uint32_t max_batch_slots = 1;
    std::vector<bool> recurrent_is_gdn_state;                      // aligned with recurrent_regions; Eq3 commits gdn_state directly
    std::vector<uint64_t> recurrent_snap_vas;                      // on-GPU HBM2 snapshot buffers (0 B PCIe bounce)
    // Post-m recurrent snapshots, one slot per speculative candidate. The writers save slot m for every m with
    // (m + 1) < M and rollback restores slot acc <= M - 2, so a batch of M needs exactly M - 1 slots; M <= 12
    // matches vj_vm_verify.hip's kMaxM = 12 bound, hence 11. Every reachable partial accept then rolls back with a
    // ~0.1 ms slot copy instead of restore_recurrent + prefill_chunk(1 + acc).
    static constexpr uint32_t kMaxVerifySnap = 11;
    std::map<uint64_t, std::pair<uint64_t, uint64_t>> recurrent_snap_map;  // live_va -> {snap_base_va, slot_bytes}
    struct BatchKernels {
        uint64_t gemm_q8 = 0, gemm_q4 = 0, gemm_w4a8 = 0, gemm_f32 = 0;
        uint64_t gemm_q8_lds = 0, gemm_w4a8_lds = 0, gemm_w4a4_lds = 0;
        uint64_t grouped_moe_q8_lds = 0, grouped_moe_q4_lds = 0;
        uint64_t evict_moe_q4 = 0, evict_moe_q8 = 0;
        uint64_t quant_batch = 0, batch_rms_q8 = 0, batch_gdn = 0, batch_fa2 = 0;
        uint64_t ar_res_rms_q8 = 0, qk_rope = 0, kv_store = 0, router_topk = 0;
        uint64_t moe_q8 = 0, moe_q4 = 0, act_mul_q8 = 0, moe_combine = 0, hc_ops = 0, batch_ar = 0, batch_argmax = 0;
        uint64_t ple_gate = 0, ple_conv = 0, mtp_fuse = 0, memcpy_u32 = 0;
        // Eq3 GDN tree pair (vj_vm_spec_ops.hsaco, VEGAJET_EQ3_GDN=1). Deliberately absent from ready(): the tree
        // launches must never gate batch_eligible, or a build without the code object loses the batched path.
        uint64_t gdn_tree_norm = 0, gdn_tree_conv = 0, gdn_tree_verify = 0, gdn_tree_commit = 0;
        // Sidecar 3 batched-prefill optional kernels (vj_prefill_w4a8.hsaco, vj_prefill_seq.hsaco); absent from ready().
        uint64_t prefill_w4a8 = 0, prefill_seq_fa2 = 0, prefill_seq_gdn = 0, prefill_seq_gdn_normq = 0;
        bool ready() const {
            return gemm_q8 && gemm_q4 && gemm_w4a8 && gemm_f32 && quant_batch && batch_rms_q8 && batch_gdn &&
                   batch_fa2 && ar_res_rms_q8 && qk_rope && kv_store && router_topk && moe_q8 && moe_q4 &&
                   act_mul_q8 && moe_combine && hc_ops && batch_ar && batch_argmax && ple_gate && ple_conv && mtp_fuse;
        }
    } batch_k;
    // Batched M-token prefill/verify scratch arena: every 1-token value at [va, va+bytes) maps to
    // batch_values + (va - values) * batch_M with stride = bytes.
    uint64_t batch_values = 0;
    uint32_t batch_M = 0;
    struct VerifyOpMeta {
        uint64_t snap_va = 0;
        uint32_t stride_elems = 0;
        uint32_t pad = 0;
    };
    struct VerifyKernels {
        uint64_t gdn_block = 0, attn_block = 0, ffn_block = 0;
        uint64_t moe_tp_straight = 0, gdn_straight = 0, gqa_straight = 0, head_straight = 0, ple_straight = 0;
        bool ready() const { return gdn_block && attn_block && ffn_block; }
    } verify_k;
    uint64_t verify_straight_desc_va = 0;
    uint64_t verify_straight_bar_va = 0;
    uint64_t verify_prof_va = 0;
    uint32_t verify_straight_sense = 0;
    struct XrayDims {
        uint32_t d = 0, hc = 0, hc_rank = 0;
        uint32_t experts = 0, top_k = 0, ff_local = 0, sh_ff = 0;
        uint32_t q_heads = 0, kv_heads = 0, head_dim = 0, gated_q = 0;
        uint32_t nk = 0, nv = 0, dk = 0, dv = 0;
        uint32_t vocab_local = 0;
        uint32_t n_gdn = 0, n_gqa = 0, n_moe = 0;
        int32_t prof_gdn_layer = -1, prof_gqa_layer = -1, prof_moe_layer = -1;
        int32_t prof_gdn_li = -1, prof_gqa_li = -1, prof_moe_li = -1;
    } xray_dims;
    // X-Ray raw M=1 byte model: "bucket|opcode number|kernel" -> {ops, weight bytes read per token} for this rank, from
    // the plan's tensor roles and this rank's weight records (routed-expert tensors scaled by top_k / n_experts).
    std::map<std::string, std::pair<uint32_t, uint64_t>> xray_bytes;
    std::vector<std::string> xray_launch_symbols; // opt-in, indexed by final M=1 dispatch (not plan layer)
    std::vector<size_t> xray_launch_plan_index;
    std::vector<uint8_t> verify_is_straight;  // indexed by launch li: 0=bytecode, 1=moe/head, 2=gdn, 3=gqa
    std::vector<uint32_t> verify_disp_li;     // parallel to verify_dispatches: launch index li
    std::vector<uint8_t> verify_disp_kind;    // parallel to verify_dispatches: 0=bytecode, 1=moe/head, 2=gdn, 3=gqa, 4=ple
    struct StraightKernels {
        uint64_t ple = 0, gdn = 0, gqa = 0, moe = 0, moe_tp = 0, head = 0;
        bool ready() const { return ple && gdn && gqa && moe && moe_tp && head; }
    } straight_k;
    uint64_t straight_desc_va = 0;
    std::vector<uint8_t> straight_desc_host;
    std::vector<uint64_t> straight_pos_offs;  // byte offsets of GqaStraightDesc::pos in straight_desc_host
    std::vector<uint8_t> launch_is_straight;  // 1 = straight-line launch (offset 8 = pos, offset 12 = (epoch<<2)|sense)
    uint32_t straight_launches_matched = 0;
    bool straight_all_attn = false;
    bool straight_all_ar = false;
    uint64_t verify_prog_va = 0, verify_side_va = 0, verify_meta_va = 0;
    std::vector<BatchDispatch> verify_dispatches;
    bool verify_eligible = false;
    bool batch_eligible = false;
    uint64_t batch_ar_va = 0;
    uint64_t batch_toks_va = 0;
    // Eq3 GDN tree scratch (VEGAJET_EQ3_GDN=1): one entry per GDN layer, keyed by the GdnDesc state VA, which is
    // unique to the layer. `launchable` is the launch precondition, not a feature flag: setup publishes it only
    // when the conv pre-pass rows and the raw projection rows the verify reads actually exist (see the GdnDelta
    // dispatch arm), so an unwired tree keeps the sequential path.
    struct Eq3Tree {
        uint64_t plan_va = 0;
        uint64_t desc_va = 0;
        uint64_t tape_va = 0;
        uint64_t pa_va = 0;
        bool launchable = false;
    };
    std::map<uint64_t, Eq3Tree> eq3_tree;
    struct BatchOpMeta {
        uint32_t stride_elems = 0;  // per-token element stride of the strided input (0 = dense op.rows*op.cols)
        uint32_t sub_off_bytes = 0; // byte offset inside that per-token value (e.g. z in qkvz, gate in qg, inj in li)
    };
    std::vector<BatchOpMeta> batch_op_meta;
    std::map<uint64_t, vm::VjExpertGemvDesc> expert_descs_host;
    std::vector<uint32_t> body_op_end;  // index of first head-launch op in prog_host (or prog_host.size())
    // Per-sequence state this rank owns (KV / latent caches, GDN state + conv ring + 16-slot rollback, indexer pools),
    // named for tests and the scorecard: (name, va, bytes).
    struct StateBuf { std::string name; uint64_t va = 0, bytes = 0; };
    std::vector<StateBuf> state;
    struct KvCacheBuf { uint64_t k_va = 0, v_va = 0, row_bytes = 0; };
    std::vector<KvCacheBuf> kv_caches;
    // Side descriptors (KvStoreDesc, VjVmFlashDesc, LatentDesc, GdnDesc, IndexerDesc, AttnMaskDesc) the stateful ops'
    // ptr0 / ptr1 point at, and the per-token fields patched before every step (position-dependent words in the
    // program and in this block). Host copies are kept so a step rewrites them without reading back.
    std::vector<vm::VjVmOpDesc> prog_host;
    std::vector<vm::VjVmOpDesc> gpu_prog_host;  // compacted/fused M=1 GPU program matching s.programs
    std::vector<uint8_t> side_host;
    uint64_t side_va = 0;
    struct Dyn { uint8_t side; uint32_t off; uint8_t kind; uint32_t arg; };  // kind: 0 pos, 1 pos+1, 2 ceil((pos+1)/arg), 3 pos/arg
    std::vector<Dyn> dyn;
    std::vector<uint64_t> engram_rows, engram_valid;  // per Engram layer: host-gathered rows [n_cols][hd], validity
    std::vector<kfd::TokenLaunch> launches;
    struct TraceValue {  // VJ_VM_TRACE (with VJ_VM_SYNC): a value one launch writes, logged after that launch
        std::string name;
        uint64_t va = 0, bytes = 0;
    };
    std::vector<std::vector<TraceValue>> launch_writes;
    std::vector<uint8_t> kernarg_host;  // host copy of the uploaded kernargs
    // Rank-0 embedded MTP drafter (blk.<mtp_idx>.* lowered at tp=1, zero draft AllReduce).
    struct MtpState {
        bool ready = false;
        uint32_t layer_id = 0, hc = 1, d_model = 0;
        float eps = 1e-6f;
        uint64_t enorm_va = 0, hnorm_va = 0;
        uint64_t eh_w_va = 0, eh_s_va = 0, eh_gemm_k = 0;
        uint32_t eh_sub4 = 0, eh_xd_mul = 1;
        uint64_t emb_va = 0, cat_q_va = 0, cat_sc_va = 0;
        uint64_t hid_va = 0;  // $hc or $x inside st->values
        uint64_t full_out_w_va = 0, full_out_s_va = 0;  // full-vocab output.weight on rank 0 when trunk head is sharded
        uint32_t full_out_rows = 0, full_out_cols = 0;
        uint32_t head_gemv_op_idx = 0;  // op index of output.weight GEMV in st->prog_host (for 3-way sharded tropical head)
        uint64_t head_hcq_va = 0, head_hcs_va = 0;  // Q8 activation + scales feeding output.weight
        bool straight_ready = false;
        bool local_fr_head = false;
        uint64_t straight_gqa_va = 0, straight_moe_va = 0, straight_head_va = 0;
        uint64_t straight_bar_va = 0;
        uint32_t straight_sense = 0;
        std::shared_ptr<RankState> st;
    } mtp;
};

constexpr uint32_t kKernargBytes = 32;  // program u64, num_ops u32, cache_policy u32, status u64, pad
constexpr uint64_t kBarrierSlotBytes = 128;  // grid barrier: counter line + sense line (64 B apart)

struct BatchJob {
    std::vector<int32_t> prompt;
    int32_t max_tokens = 1;
    serve::TokenSink sink;
    serve::GenerateResult res;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
};

struct Replica {
    std::vector<uint32_t> ranks;  // backend ranks
    std::vector<RankState> st;
    std::vector<int32_t> history;  // tokens of the current sequence (slot 0, Engram / PLE n-gram hash)
    std::vector<std::vector<int32_t>> slot_history;  // per-slot token history for continuous batching (slots 0..max_batch_slots-1)
    std::vector<uint8_t> emb_raw;  // persistent per-token scratch (zero heap allocs in step())
    std::vector<uint8_t> zero_scratch;  // per-replica zero buffer for fast reset_slot()
    std::vector<float> emb_row, emb_zeros, emb_hc;
    std::mutex mu;
    // Continuous batching scheduler (active only when max_batch_slots > 1 && verify_eligible)
    std::mutex sched_mu;
    std::condition_variable sched_cv;
    std::deque<BatchJob*> pending_jobs;
    std::atomic<uint32_t> inflight_jobs{0};
    bool sched_stop = false;
    bool sched_active = false;
    std::thread sched_thread;
    uint64_t parity_position = ~uint64_t{0};  // one requested diagnostic position, never a timing sample
    struct XrayStep {
        double emb_us = 0.0, upload_us = 0.0, gpu_us = 0.0, download_us = 0.0, rollback_us = 0.0;
        uint32_t M = 0, pos0 = 0;
        bool has_subprof = false;
        // Full per-rank, per-launch 16x uint64_t timestamps from bar_base+128 (zero extrapolation!)
        std::vector<std::vector<std::array<uint64_t, 16>>> all_ts;
        // Raw M=1 step(): host work before submit, submit + wait on every rank, the VJ_VM_OP_PROFILE in-program
        // buckets (ms, rank 0; m1_has_op only when the profile bit is set) and, under VJ_VM_SYNC, per-kernel
        // (launch count, ms) of the serialized launches.
        double m1_pre_us = 0.0, m1_gpu_us = 0.0;
        bool m1_has_op = false;
        double m1_op_ms[10] = {};
        uint32_t m1_focus = 0;                  // opcode timed alone in bucket 9 this step (0: none)
        bool m1_sync = false;                   // VJ_VM_SYNC step: one launch at a time (per-kernel times, inflated wall)
        std::vector<uint32_t> m1_focus_cycle;   // {0, each "Other" opcode of the programs}
        std::vector<std::tuple<std::string, uint32_t, double>> m1_kinds;
        bool capture_shapes = false;  // set only around sampled raw generation steps
        bool shape_baseline = false;  // collect an adjacent un-serialized, unfocused wall measurement
        bool shape_sample = false;
        std::vector<xray::Record> m1_shapes;
    } xray;
};

// HY4 Engram on the host: the hash parameters and the mapped n-gram table (never uploaded, never mlocked).
struct EngramHost {
    bool on = false;
    blueprint::EngramHash hash;
    std::vector<uint32_t> layers;  // injecting layers, in order
    uint32_t n_gram = 0, n_head = 0, n_cols = 0, head_dim = 0;
    std::string table;             // tensor name
    uint32_t type = 0;
    uint64_t row_bytes = 0, rows = 0;
    const uint8_t* base = nullptr;
    void* map = nullptr;
    uint64_t map_bytes = 0;
    int fd = -1;
    // last token's gather (for tests)
    std::vector<int32_t> last_ids;
    std::vector<float> last_rows, last_valid;
};

// qwen4exp PLE on the host: the n-gram hash and the mapped per_layer_token_embd table (rows gathered per token).
struct PleHost {
    bool on = false;
    vmplan::PleHash hash;
    uint32_t dim = 0, type = 0;
    uint64_t row_bytes = 0, rows = 0;
    const uint8_t* base = nullptr;
    void* map = nullptr;
    uint64_t map_bytes = 0;
    int fd = -1;
};

class VmEngine : public universal::Engine {
public:
    // Builds every replica; false (and *why) on any setup failure, with nothing half-initialised in use.
    static std::unique_ptr<VmEngine> create(const universal::Executor& ex, std::shared_ptr<Backend> be, Options opt,
                                            std::string* why);
    serve::GenerateResult generate(const serve::GenerateRequest& req, const serve::TokenSink& sink) override;
    std::string name() const override { return "universal-vm/" + be_->name(); }
    const vmplan::TokenPlan& plan() const { return plan_; }
    const spec::SpecPlan& spec_plan() const { return spec_plan_; }
    const std::vector<std::unique_ptr<Replica>>& replicas() const { return reps_; }
    uint32_t ops_per_token() const { return ops_; }
    const EngramHost& engram() const { return eng_; }
    uint64_t sequence_resets() const { return resets_.load(); }
    uint32_t active_sessions() const { return active_sessions_.load(); }
    // Layouts the descriptors cannot express yet (named, never silently bound): reported in the scorecard.
    const std::vector<std::string>& gaps() const { return gaps_; }
    ~VmEngine() override;

private:
    VmEngine() = default;
    bool setup_replica(const universal::Executor& ex, Replica& r, std::string* why);
    bool setup_engram(const universal::Executor& ex, std::string* why);
    bool engram_step(Replica& r, int32_t tok, uint32_t pos, std::string* why);
    bool setup_ple(const universal::Executor& ex, std::string* why);
    bool ple_step(Replica& r, uint32_t pos, std::string* why);
    bool step(Replica& r, int32_t tok, uint32_t pos, int32_t* next, std::string* why, bool need_logits = true,
              bool check_io = true);
    bool snapshot_recurrent(Replica& r, std::vector<std::vector<std::vector<uint8_t>>>* snap, std::string* why);
    bool restore_recurrent(Replica& r, const std::vector<std::vector<std::vector<uint8_t>>>& snap, std::string* why);
    bool restore_recurrent_slot(Replica& r, uint32_t slot, std::string* why, bool skip_gdn_state = false);
    bool commit_eq3_gdn(Replica& r, uint32_t M, uint32_t commit_a, std::string* why);
    bool step_batch(Replica& r, int32_t root_tok, const std::vector<int32_t>& draft, uint32_t pos0,
                    std::vector<int32_t>* accepted_out, int32_t* bonus_out, std::string* why);
    bool step_tree(Replica& r, const spec::VerifyTree& tree, uint32_t tree_kind, uint32_t pos0,
                   std::vector<int32_t>* accepted_out, int32_t* bonus_out,
                   std::vector<uint32_t>* path_rows_out, std::string* why);
    bool verify_batch(Replica& r, const int32_t* toks, uint32_t pos0, uint32_t M, int32_t* preds_out,
                      bool save_verify_snaps, std::string* why, uint32_t tree_kind = 0u);
    // True M-token batched prefill chunk over vj_vm_gemm.hsaco + vj_vm_batch_ops.hsaco (1 doorbell/chunk).
    bool prefill_chunk(Replica& r, const int32_t* toks, uint32_t pos0, uint32_t M, std::string* why,
                       int32_t* preds_out = nullptr, bool save_verify_snaps = false,
                       bool use_eq3_verify = false, uint32_t slot_id = 0u);
    // Multi-sequence weight-once decode step (B = 1..12 independent sequences on one replica, 1 doorbell).
    bool step_decode_batch(Replica& r, const uint32_t* slot_ids, const uint32_t* slot_pos, const int32_t* toks,
                           uint32_t B, int32_t* preds_out, std::string* why);
    bool reset_slot(Replica& r, uint32_t slot_id, std::string* why);
    bool mtp_run(Replica& r, const int32_t* toks, uint64_t hid_va, uint32_t pos0, uint32_t M, int32_t* draft_out,
                 std::string* why, int32_t* draft_out2 = nullptr);
    bool prefill_batch(Replica& r, const std::vector<int32_t>& prompt, uint32_t* pos, int32_t* next, std::string* why);
    void batch_worker_loop(Replica& r);
    serve::GenerateResult generate_batched(Replica& r, const serve::GenerateRequest& req, const serve::TokenSink& sink);
    std::shared_ptr<Backend> be_;
    Options opt_;
    vmplan::TokenPlan plan_;
    std::unique_ptr<vmaudit::Report> audit_;
    spec::SpecPlan spec_plan_;
    EngramHost eng_;
    PleHost ple_;
    uint32_t plan_hc_ = 0;  // hyper-connection streams ($hc = plan_hc_ copies of the embedding)
    // VEGAJET_EQ3_GDN=1: allocate the Eq3 GDN tree scratch and allow the tree verify launch. Unset or 0 leaves
    // every tree allocation, upload and dispatch out of the binary's runtime path (today's behaviour).
    bool eq3_gdn_ = false;
    std::atomic<uint64_t> resets_{0};
    std::atomic<uint32_t> active_sessions_{0};
    std::vector<std::string> gaps_;
    std::unique_ptr<WeightStreamer> emb_;  // token_embd rows gathered on the host per token (step 2 embedding)
    int emb_fd_ = -1;
    uint64_t emb_off_ = 0;
    uint64_t emb_cols_ = 0;
    uint64_t emb_rows_ = 0;
    uint64_t emb_rb_ = 0;
    uint32_t emb_type_ = 0;
    bool reset_sequence(Replica& r, std::string* why);
    std::vector<std::unique_ptr<Replica>> reps_;
    std::atomic<uint32_t> rr_{0};
    uint32_t ops_ = 0;
};

// Host-memory backend. `model(ctx)` returns the greedy next token of a context: it stands in for the kernels'
// numerics; everything else (arena tiers, descriptor bytes, AQL packets, doorbells, peer sharing) is real.
class MockBackend : public Backend {
public:
    MockBackend(uint32_t ranks, uint64_t arena_bytes, std::function<int32_t(const std::vector<int32_t>&)> model);
    std::string name() const override { return "mock"; }
    bool computes() const override { return false; }
    uint32_t ranks() const override { return static_cast<uint32_t>(r_.size()); }
    kfd::KfdArena& arena(uint32_t rank) override { return r_[rank].arena; }
    bool upload(uint32_t rank, uint64_t va, const void* src, size_t bytes, std::string* why) override;
    bool download(uint32_t rank, void* dst, uint64_t va, size_t bytes, std::string* why) override;
    bool kernel(uint32_t rank, const std::string& name, uint64_t* kernel_object, std::string* why) override;
    bool share(uint32_t owner, uint64_t va, uint64_t bytes, std::string* why) override;
    bool submit_token(uint32_t rank, const std::vector<kfd::TokenLaunch>& launches, const std::vector<uint8_t>& kernargs,
                      std::string* why) override;
    bool wait(uint32_t rank, std::string* why) override;
    // inspection
    struct Rank {
        kfd::KfdArena arena;
        std::map<uint64_t, std::vector<uint8_t>> mem;  // uploaded regions by VA
        std::vector<kfd::AqlDispatchPacket> ring;
        volatile uint64_t wptr = 0, rptr = 0, doorbell = ~0ull;
        kfd::KfdAqlQueue q;
        uint64_t doorbells = 0, packets = 0;
        std::map<std::string, uint64_t> kernels;
        std::vector<int32_t> ctx;
        uint64_t io = 0;  // learned from the first token's kernarg
    };
    std::vector<Rank>& state() { return r_; }
    std::vector<std::pair<uint32_t, uint64_t>> shared;  // (owner, va)
    bool read(uint32_t rank, uint64_t va, void* dst, size_t bytes) const;

private:
    std::vector<Rank> r_;
    std::function<int32_t(const std::vector<int32_t>&)> model_;
};

// Real device backend over core/kfd_device. open() refuses unless built with the GPU runtime and VJ_ALLOW_GPU=1.
std::shared_ptr<Backend> open_kfd_backend(uint32_t ranks, const std::string& hsaco_dir, std::string* why);

// The engine factory for universal::ExecutorOptions::engine_factory. With `backend` empty it opens the KFD
// backend (and so fails cleanly in ctest / without VJ_ALLOW_GPU=1).
universal::EngineFactory make_factory(Options opt, std::shared_ptr<Backend> backend = {}, std::string hsaco_dir = {});

}  // namespace vegajet::vmengine
