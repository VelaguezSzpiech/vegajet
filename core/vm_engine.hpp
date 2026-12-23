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
#include "core/prefill_w23.hpp"
#include "core/ds41_slot_runtime.hpp"
#include "core/ds41_verify_rows.hpp"
#include "core/ds41_verify_tree.hpp"
#include "core/vjlg_dump.hpp"

#include "core/vm_plan_audit.hpp"

#include "core/hy4_fast_batch.hpp"
#include "core/fast_prefill_suite.hpp"
#include "core/kfd_device.hpp"
#include "core/spec_discovery.hpp"
#include "core/spec_tree.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_aql.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_ds41_engram_host.hpp"
#include "core/engram_dma.hpp"
#include "core/ds41_engram_async_stage.hpp"
#include "core/vm_layer_program.hpp"
#include "core/vm_lower_qwen4exp.hpp"
#include "core/prefix_cache_12g.hpp"
#include "core/host_cache_budget.hpp"
#include "core/vm_weight_upload.hpp"
#include "core/dspark_dyn_shortlist.hpp"
#include "core/ds41_phrase_slots.hpp"
#include "core/vm_xray_shape.hpp"
#include "ops/kernels/vj_vm_ar.hpp"
#include "ops/kernels/vj_vm_desc.hpp"

#include <array>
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

namespace vegajet::dfly2 {
class HostModel;
class GpuDrafter;
}  // namespace vegajet::dfly2

namespace vegajet::dumphidden {
class Sink;
}  // namespace vegajet::dumphidden
namespace vegajet::logitsdump {
class VjlgWriter;
}  // namespace vegajet::logitsdump

namespace ds41::driftguard { struct Request; }

namespace vegajet::sampling { struct CommittedLoopGuard; }
namespace vegajet::vmengine {

struct Ds41VerifyPass;
struct Ds41VerifyTemplateCache;

struct BatchDispatch {
    uint64_t kernel_object = 0;
    uint32_t grid_x = 1, grid_y = 1, grid_z = 1;
    uint32_t wg_x = 256, wg_y = 1, wg_z = 1;
    // Keep the 272 B DS41 verify_down inline so verify can use the pre-baked ring path.
    uint8_t kernarg[288] = {};
    uint32_t kernarg_bytes = 0;
    bool barrier = true;
    // BAR0 / cross-rank collective preflight metadata (core/vj_preflight_guards.hpp).
    uint8_t system_collective = 0;   // AMDA §2.3 SYSTEM fence boundary
    uint8_t bar0_collective = 0;     // BAR0 AllReduce or BAR0 tropical argmax mailbox
    uint8_t bar0_tropical = 0;
    uint8_t bar0_epoch_stream = 0;   // 0 = AllReduce epoch, 1 = head handoff/mailbox epoch
    // W72: BAR0 collective whose only cross-agent memory is the UC P2P mailbox (every rank's RankState::rx_uc).
    // Read only by the strict verify fence policy under VJ_AQL_VERIFY_BAR0_AGENT=1.
    uint8_t bar0_uc = 0;
    uint32_t bar0_tiles = 0;
    uint32_t bar0_epoch = 0;
    uint64_t bar0_va = 0;
};

// Reusable host preflight over a BatchDispatch list: converts the BAR0 metadata and runs
// preflight_guards::check_bar0_batch_safety (ar_tiles<=64, SYSTEM fence, monotonic epoch, non-zero VA,
// chunk packets < 2048). Returns false with *why on the first violation; touches no backend state.
inline bool bar0_batch_preflight(const std::vector<BatchDispatch>& dispatches, uint64_t chunk_packets,
                                 std::string* why, uint64_t prev_epoch0 = 0, uint64_t prev_epoch1 = 0) {
    std::vector<vegajet::preflight_guards::Bar0DispatchCheck> bc;
    bc.reserve(dispatches.size());
    for (const auto& d : dispatches) {
        vegajet::preflight_guards::Bar0DispatchCheck c;
        c.kernel_object = d.kernel_object;
        c.va = d.bar0_va;
        c.ar_tiles = d.bar0_tiles;
        c.epoch = d.bar0_epoch;
        c.epoch_stream = d.bar0_epoch_stream;
        c.is_bar0 = d.bar0_collective != 0;
        c.system_collective = d.system_collective != 0;
        c.tropical_argmax = d.bar0_tropical != 0;
        bc.push_back(c);
    }
    const auto g = vegajet::preflight_guards::check_bar0_batch_safety(bc, chunk_packets, prev_epoch0, prev_epoch1);
    if (!g.ok) {
        if (why) *why = g.why;
        return false;
    }
    return true;
}

class StepUploads;

class Backend {
public:
    virtual ~Backend() = default;
    virtual uint64_t bind_kapatch_table(const void*, uint64_t) { return 0; }
    virtual std::string name() const = 0;
    virtual uint32_t ranks() const = 0;
    virtual kfd::KfdArena& arena(uint32_t rank) = 0;
    virtual bool upload(uint32_t rank, uint64_t va, const void* src, size_t bytes, std::string* why) = 0;
    // Coalesced multi-range upload for one rank. The default preserves the historical per-range upload() order
    // (so mock backends and tests observe one coalesced call per disjoint VA segment); the KFD backend batches
    // every range into one AQL submit/wait per rank.
    struct UploadRange {
        uint64_t va = 0;
        const void* src = nullptr;
        size_t bytes = 0;
    };
    virtual bool upload_ranges(uint32_t rank, const UploadRange* ranges, size_t n, std::string* why) {
        for (size_t i = 0; i < n; ++i)
            if (!upload(rank, ranges[i].va, ranges[i].src, ranges[i].bytes, why)) return false;
        return true;
    }
    // Same source bytes to one or more rank destinations. KFD stages the source once in its
    // pinned arena and broadcasts with kfd_step_inputs; the default preserves per-rank upload().
    struct SharedUpload {
        uint32_t rank = 0;
        uint64_t va = 0;
    };
    virtual bool upload_many_same(const SharedUpload* dsts, size_t n, const void* src, size_t bytes, std::string* why) {
        for (size_t i = 0; i < n; ++i)
            if (!upload(dsts[i].rank, dsts[i].va, src, bytes, why)) return false;
        return true;
    }
    // Multi-range zero-copy broadcast: ranges[i] is a source/byte range; dsts[t*nranges+i]
    // is its destination VA on ranks[t]. Same source bytes go to every rank.
    struct SharedRange {
        const void* src = nullptr;
        size_t bytes = 0;
    };
    virtual bool upload_many_same_ranges(const uint32_t* ranks, size_t nranks, const SharedRange* ranges,
                                         size_t nranges, const uint64_t* dsts, std::string* why) {
        if ((!ranks && nranks) || (!ranges && nranges) || (!dsts && nranks && nranges)) return false;
        for (size_t t = 0; t < nranks; ++t)
            for (size_t i = 0; i < nranges; ++i) {
                const uint64_t va = dsts[t * nranges + i];
                if (!va || !ranges[i].src || !ranges[i].bytes) continue;
                if (!upload(ranks[t], va, ranges[i].src, ranges[i].bytes, why)) return false;
            }
        return true;
    }
    virtual bool download(uint32_t rank, void* dst, uint64_t va, size_t bytes, std::string* why) = 0;
    // Independent downloads from several ranks. Same result as one download() per request in array order; a backend
    // may run them concurrently (KFD: one copy packet per rank, one doorbell per rank, one wait for all of them).
    struct DownloadRequest {
        uint32_t rank = 0;
        void* dst = nullptr;
        uint64_t va = 0;
        size_t bytes = 0;
    };
    virtual bool download_many(const DownloadRequest* reqs, size_t n, std::string* why) {
        for (size_t i = 0; i < n; ++i)
            if (!download(reqs[i].rank, reqs[i].dst, reqs[i].va, reqs[i].bytes, why)) return false;
        return true;
    }
    virtual bool kernel(uint32_t rank, const std::string& name, uint64_t* kernel_object, std::string* why) = 0;
    virtual std::string kernel_symbol(uint32_t, uint64_t) const { return {}; }
    // Makes [va, va + bytes) owned by `owner` addressable from every other rank of this backend (same VA).
    virtual bool share(uint32_t owner, uint64_t va, uint64_t bytes, std::string* why) = 0;
    // Known CU count for kernels that require whole-grid residency (zero = unknown).
    virtual uint32_t compute_units(uint32_t) const { return 0; }
    // AllReduce receive buffer and flag array of `rank`, already addressable from every rank at the same VA and
    // coherent for cross-GPU polling. false = the backend has none (the engine then allocates in the arena + share()).
    virtual bool peer_buffers(uint32_t rank, uint64_t rx_bytes, uint64_t flag_bytes, uint64_t* rx, uint64_t* flag) {
        (void)rank, (void)rx_bytes, (void)flag_bytes, (void)rx, (void)flag;
        return false;
    }
    // kernargs: the launches' kernarg bytes (kKernargBytes each, same as uploaded at the launches' kernarg VAs).
    virtual bool submit_token(uint32_t rank, const std::vector<kfd::TokenLaunch>& launches,
                              const std::vector<uint8_t>& kernargs, std::string* why) = 0;
    // One token on several ranks: launches[0, count) of each entry with kernargs (count * kKernargBytes bytes).
    // Same result as one submit_token per entry, in entry order. A backend may publish a short head of every rank
    // first so all ranks start within a few packets of each other while the tails are still being written.
    struct TokenSubmission {
        uint32_t rank = 0;
        const std::vector<kfd::TokenLaunch>* launches = nullptr;  // the first `count` entries are submitted
        const std::vector<uint8_t>* kernargs = nullptr;           // >= count * kernarg_stride bytes
        size_t count = 0;
        // VJ_DS41_TAG_MRI=1 (KFD backend only): interleave vj_kfd_stamp_realtime(stamp_va, i) before launch 0
        // and after every launch i of this submission in the same zero-sync AQL batch (chunked under the ring cap).
        bool tag_mri = false;
        uint64_t stamp_va = 0;
        uint64_t stamp_kernel_object = 0;
        // DSpark Ultra V3 cached proposal: use strict verify fence policy on
        // its BAR0 collectives and downgrade audited UC mailboxes to AGENT.
        bool dspark_proposal = false;
    };
    virtual bool kapatch_proposal_specs(const TokenSubmission&, size_t,
                                         std::vector<kfd::AqlPrebakedDispatch>&) { return false; }
    struct RawSlice;
    virtual bool submit_raw_slice(RawSlice&, const TokenSubmission*, size_t, size_t, std::string* why) {
        if (why) *why = "raw slice replay unavailable";
        return false;
    }
    // A collective slice requires all-or-none publication. Never silently fall
    // back to a backend's independent per-rank doorbells.
    virtual bool submit_engram_group(const TokenSubmission*, size_t, size_t, std::string* why) {
        if (why) *why = "coordinated Engram submission unavailable";
        return false;
    }
    virtual bool submit_tokens(const TokenSubmission* subs, size_t n, size_t kernarg_stride, std::string* why) {
        for (size_t i = 0; i < n; ++i) {
            const auto& s = subs[i];
            if (s.count == s.launches->size() && s.kernargs->size() == s.count * kernarg_stride) {
                if (!submit_token(s.rank, *s.launches, *s.kernargs, why)) return false;
                continue;
            }
            const std::vector<kfd::TokenLaunch> l(s.launches->begin(),
                                                  s.launches->begin() + static_cast<std::ptrdiff_t>(s.count));
            const std::vector<uint8_t> ka(s.kernargs->begin(),
                                          s.kernargs->begin() + static_cast<std::ptrdiff_t>(s.count * kernarg_stride));
            if (!submit_token(s.rank, l, ka, why)) return false;
        }
        return true;
    }
    // Batched M>1 dispatch submission (1 doorbell for all dispatches in the batch; vj_vm_gemm.hsaco kernels).
    virtual bool submit_batch_dispatches(uint32_t rank, const std::vector<BatchDispatch>& dispatches, std::string* why) {
        (void)rank; (void)dispatches; (void)why;
        return false;
    }
    // Batched verify submission (VEGAJET_DS41_VERIFY / batched speculative verify). Backends with a pre-baked
    // replay path use the larger single-ring verify window (kAqlVerifyChunkCapPackets) and strict AGENT fences on
    // every non-system_collective dispatch, keeping SYSTEM strictly on BAR0 collectives. Default: ordinary batch.
    virtual bool submit_batch_dispatches_verify(uint32_t rank, const std::vector<BatchDispatch>& dispatches,
                                                std::string* why) {
        return submit_batch_dispatches(rank, dispatches, why);
    }
    struct VerifyAqlReport {
        uint32_t rank;
        size_t packets;
        kfd::PrebakedStatus status;
        bool reused, attempted;
        std::string reason;
    };
    virtual bool submit_batch_dispatches_verify_profiled(uint32_t rank, const std::vector<BatchDispatch>& ds,
            std::vector<VerifyAqlReport>&, double&, std::string* why) {
        return submit_batch_dispatches_verify(rank, ds, why);
    }
    // Independent verify submission slices (e.g. the 3 async-Engram chunks) each keep their
    // own prebaked replay cache entry keyed by cache_key. Default forwards to the ordinary API.
    virtual bool submit_batch_dispatches_verify_chunk(uint32_t rank, const std::vector<BatchDispatch>& ds,
                                                      uint64_t, std::string* why) {
        return submit_batch_dispatches_verify(rank, ds, why);
    }
    virtual bool submit_batch_dispatches_verify_chunk_profiled(uint32_t rank,
            const std::vector<BatchDispatch>& ds, uint64_t chunk_key, std::vector<VerifyAqlReport>& reports,
            double& preflight_ms, std::string* why) {
        (void)chunk_key;
        return submit_batch_dispatches_verify_profiled(rank, ds, reports, preflight_ms, why);
    }
    // Mechanical AQL / work-item / BAR0 preflight for a batch of `tokens_m` tokens: every individual ring chunk
    // must be strictly < 2048 (the batch is split into safe chunks when dispatches * M exceeds one chunk),
    // every BatchDispatch.grid_x must be work-items divisible by wg_x, and every BAR0 collective must carry
    // system_collective=1, ar_tiles<=64, a monotonic non-zero epoch and a non-zero VA. Fails closed before any
    // backend enqueues a packet.
    bool submit_batch_dispatches(uint32_t rank, const std::vector<BatchDispatch>& dispatches, uint32_t tokens_m,
                                 std::string* why) {
        if (const auto g = vegajet::preflight_guards::check_aql_chunked_packet_count(dispatches.size(), tokens_m);
            !g.ok) {
            if (why) *why = g.why;
            return false;
        }
        for (const auto& d : dispatches) {
            const auto g = vegajet::preflight_guards::check_workitem_grid(d.grid_x, d.grid_y, d.grid_z, d.wg_x, d.wg_y, d.wg_z);
            if (!g.ok) {
                if (why) *why = g.why;
                return false;
            }
        }
        if (!bar0_batch_preflight(dispatches,
                                  std::min<uint64_t>(dispatches.size(), vegajet::preflight_guards::kAqlChunkCapPackets),
                                  why))
            return false;
        return submit_batch_dispatches(rank, dispatches, why);
    }
    // Verify-batch preflight + submit: the dispatch list is already expanded over M (tokens_m = 1), every
    // expanded chunk uses kAqlVerifyChunkCapPackets, grids stay work-items and every BAR0 collective must carry
    // system_collective=1 + tiles<=64 + strictly monotonic epochs + non-zero VA before any backend enqueue.
    bool submit_batch_dispatches_verify(uint32_t rank, const std::vector<BatchDispatch>& dispatches,
                                        uint32_t tokens_m, std::string* why) {
        return preflight_batch_dispatches_verify(dispatches, tokens_m, why) &&
               submit_batch_dispatches_verify(rank, dispatches, why);
    }
    static bool preflight_batch_dispatches_verify(const std::vector<BatchDispatch>& dispatches,
                                                  uint32_t tokens_m, std::string* why) {
        namespace pg = vegajet::preflight_guards;
        if (const auto g = pg::check_aql_chunked_packet_count(dispatches.size(), tokens_m, pg::kAqlRingPackets,
                                                              pg::kAqlVerifyChunkCapPackets);
            !g.ok) {
            if (why) *why = g.why;
            return false;
        }
        for (const auto& d : dispatches) {
            if (const auto g = pg::check_workitem_grid(d.grid_x, d.grid_y, d.grid_z, d.wg_x, d.wg_y, d.wg_z); !g.ok) {
                if (why) *why = g.why;
                return false;
            }
        }
        return bar0_batch_preflight(dispatches,
                                     std::min<uint64_t>(dispatches.size(), pg::kAqlVerifyChunkCapPackets), why);
    }
    // True only when submit_batch_dispatches() really executes the vj_vm_gemm batch kernels. Conservative default:
    // false. The engine marks a replica batch_eligible (batched prefill, batched verify, MTP, continuous batching)
    // only when this is true, so such backends take the per-token paths without any environment override.
    virtual bool supports_batch_dispatch() const { return false; }
    virtual bool wait(uint32_t rank, std::string* why) = 0;
    virtual bool snapshot_queue_state(uint32_t, kfd::QueueSnapshot&) const noexcept { return false; }
    virtual bool wait_engram_rank(uint32_t rank, std::string* why) { return wait(rank, why); }
    // PCI BDF of `rank` (e.g. "dddd:bb:dd.f") for hw_profile.json bandwidth-weighted TP sharding; empty on mocks.
    virtual std::string rank_bdf(uint32_t rank) const { (void)rank; return {}; }
    virtual double xray_ticks_per_us(uint32_t rank) const { (void)rank; return 0.0; }
    // True when submitted programs really execute (GPU, CPU interpreter): the engine then gathers the embedding row
    // and reads the head's logits per token. The bookkeeping mock does not compute and keeps the IoBlock path.
    virtual bool computes() const { return true; }
    // Judge warm A/B: point every kernel this backend resolved at the same-named kernel of the code objects in `dir`
    // (host state, weights and kernargs untouched). Only valid when host code is identical between the arms.
    virtual bool reset_peer_state() { return false; }
    virtual uint64_t code_generation() const { return 0; }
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

struct PrefillUpload {
    uint64_t va = 0;
    std::vector<uint8_t> bytes;
};

// Validate, upload staged descriptors, submit/wait every AQL slice and status-check all ranks for one
// batched-prefill chunk batch. All pending slices across all ranks are validated before any upload or
// submit; a rank submit failure drains already-submitted ranks before returning false.
bool flush_prefill_batches(Backend& be,
                           const std::vector<uint32_t>& ranks,
                           const std::vector<uint64_t>& io_vas,
                           const std::vector<uint64_t>& fast_desc_vas,
                           std::vector<std::vector<BatchDispatch>>& pending,
                           std::vector<std::vector<uint8_t>>& fast_stage,
                           std::vector<std::vector<PrefillUpload>>& staged_uploads,
                           std::vector<uint32_t>& last0,
                           std::vector<uint32_t>& last1,
                           std::string* why, w23::Probe* probe = nullptr);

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
    // Whole-checkpoint override buffers (pack mode): WeightStreamer serves these bytes instead of the pack's range.
    std::map<std::string, std::vector<uint8_t>> source_overrides;
    // --dump-hidden FILE.npz: per-layer residual-stream capture in step(). Empty = off (zero overhead default path).
    std::string dump_hidden_path;
    // --dump-logits FILE.vjlg (or VEGAJET_LOGITS_DUMP): VJLG v1 full-vocabulary logits of each request's
    // final prefill position, for exact KLD with eval/kld.py. Empty = off.
    std::string dump_logits_path;
    // A token plan lowered outside the blueprint path (core/vm_lower_ds41 from a converted pack's checkpoint config). When set it
    // replaces vmplan::build_token_plan(description, ...); every check that follows (rank bound, completeness, AQL slot guard)
    // runs on it exactly as on a built plan.
    std::shared_ptr<const vmplan::TokenPlan> plan_override;
    // DS41 Engram (Opus MLA_VK_SEAM_SPEC s4): the external two-region tables (pack.json `external`) and the hash-table image. Needed iff
    // the plan has a Ds41Engram launch; the engine refuses to attach without them (VJ_DS41_ENGRAM=0 plans none).
    std::vector<vmds41::EngramSource> ds41_engram_sources;
    std::string ds41_engram_tables;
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
    bool bf16_exact = false;         // Genesis PW-06: lossless BF16 packed from F32 (all low-16 bits == 0)
    uint8_t dspark_markov_format = 0; // draft-only encoding; never select the router BF16 reduction
    bool router_q8 = false;          // VEGAJET_ROUTER_Q8=1: ffn_gate_inp.weight re-encoded as VJ_Q8_DP4A
    uint8_t genesis_w4 = 0;          // Genesis W4: 0 as planned, 1 VJ_Q4_DOT8 image, 2 VJ_Q4_A8 image (GemvQ4A8),
                                     // 3 PW-OM1 VJ_G3_S32 image (GemvQ4A8 + Q3Weights, vj_hy4_mla_straight only)
    // routed experts: the image holds every expert's slab plane by plane; bytes of one slab in plane 0 / plane 1
    uint32_t experts = 1;
    uint64_t expert_w_stride = 0, expert_s_stride = 0;
    // VJ_DS41_Q2_ROUTED_OVERLAY / VJ_DS41_Q2_REPACK_AT_LOAD: this signed FITQ routed bank holds VJ_Q2G64
    // records (vj_ds41_q2_ffn.hpp) instead of T3 ones; only the Q2 raw route binds it.
    uint8_t q2_routed = 0;
    // VJ_IQ_PACKED projections: the GGML disk type and the scale / sign / index planes (expert 0's slab of each),
    // with the bytes of one expert slab per plane (GemvIqPacked, IqGemvDesc / VjExpertIqGemvDesc)
    uint32_t disk_type = 0;
    bool iq = false;
    bool moe_w4 = false;   // VEGAJET_MOE_W4_DOT8=1: routed Q4_K expert image repacked as VJ_Q4_DOT8 (plane0 then scales)
    bool q8_rows = false;  // LatentAttention value operand kept as its Q8_0 disk rows (aux0 = kLatentValueQ8_0)
    bool latent_value = false;  // bound as a LatentAttention value: FP32 rows, or Q8_0 rows when q8_rows
    // Extreme-2C (VEGAJET_GENESIS_KV_W4=1): the compact attn_v_b / attn_k_b rows re-encoded as the VJ_Q4_DOT8 image
    // (nibble plane, then FP16 scale plane at va + rows * cols / 2). Always set together with q8_rows, so every by-name
    // reader that refuses q8_rows refuses these too; only vj_hy4_mla_straight decodes them.
    bool w4_rows = false;
    // Ling W4 MLA (VJ_LING_W4_MLA_STRAIGHT): attn_k_b / attn_v_b stored as compact FP16 rows (2 B per weight)
    // instead of the FP32 image. Only the straight-line W4 MLA kernels decode it; the old bytecode path refuses it.
    bool f16_rows = false;
    bool fp8_native = false;  // grouped wo_a: E4M3 codes ++ UE8M0 scale grid (WeightRec::bytes = both)
    bool woa_w4 = false;      // VJ_DS41_WOA_W4=1: grouped wo_a uploaded as two-plane VJ_Q4_DOT8 (hits olora_wo_a_w4_kernel)
    bool qkv_w4 = false;      // VJ_DS41_QKV_W4=1 (+ TRUNK_ALL_W4 extras): verbatim FP8 uploaded as two-plane VJ_Q4_DOT8 (W4A8), no FP8 image kept
    // VJ_DS41_K7_MOE=1: the six routed / shared FFN tensors of a layer that runs the k7 launches are uploaded ROW-INTERLEAVED (each output row =
    // its codes then its own {scale, zero-point} halves, core/subwave_upload.hpp), not planar. `va` is the image base, expert_w_stride the
    // bytes of one expert's slab; scale_va stays 0. The bytecode kernels cannot read this layout: only the k7 launches bind such a record.
    bool row_il = false;
    // VJ_DS41_FAST_PREFILL=1: the six routed / shared FFN tensors also carry a row-interleaved copy in
    // `row_il_va` for the grouped Q3/W4 prefill kernels. The planar image in `va` stays authoritative for
    // the M = 1 decode / fallback kernels, so decode is untouched even with the lever armed.
    bool row_il_extra = false;
    uint64_t row_il_va = 0, row_il_bytes = 0;
    uint64_t iq_plane[3] = {0, 0, 0}, iq_stride[3] = {0, 0, 0};
};

struct RankState {
    uint64_t io = 0, act = 0, rx = 0, rx_bytes = 0, flag = 0, programs = 0, kernargs = 0;
    // rx/flag are the KFD PEER_BAR_P2P mailbox slices (VRAM|PUBLIC|COHERENT[|UNCACHED] -> MTYPE_UC on every GPU,
    // gmc_v9_0_get_coherence_flags default branch). false: arena + share() fallback (MTYPE_NC, L2-cacheable).
    bool rx_uc = false;
    uint64_t ds41_head_batch_activation = 0, ds41_head_batch_part = 0, ds41_head_batch_bar = 0;
    uint32_t ds41_head_batch_cus = 0;
    uint64_t argmax_pair_va = 0, argmax_flag_va = 0;  // BAR0 tail slots for 8-byte tropical argmax semiring
    uint64_t mtp_head_desc_va = 0, mtp_head_hcq_va = 0, mtp_head_hcs_va = 0, mtp_head_bar_va = 0;
    uint32_t mtp_head_vocab_local = 0;  // rows of this rank's MTP head descriptor (0 = empty shard, skip launch)
    uint32_t mtp_head_sense = 0;
    // VJ_DS41_DSPARK_HEAD_Q2=1: separate VJ_Q2_DOT8 (g=64) copy of this rank's global head shard, used only by
    // the DSpark draft head. The target verify head (/output.weight) stays on its original lossless image.
    uint64_t draft_head_q2_va = 0, draft_head_q2_meta_va = 0, draft_head_q2_bytes = 0;
    uint32_t draft_head_q2_rows = 0, draft_head_q2_row0 = 0;
    // VJ_DS41_HEAD_Q2_SCREEN=1: separate VJ_Q2_DOT8 copy of this rank's target head shard (for the two-stage
    // screen/rescore LM head) + per-rank scratch [6][256] candidate pairs and [6][rows] fp32 screen logits.
    uint64_t screen_head_q2_va = 0, screen_head_q2_meta_va = 0, screen_head_q2_bytes = 0;
    uint32_t screen_head_q2_rows = 0, screen_head_q2_row0 = 0;
    uint64_t screen_head_cand_va = 0, screen_head_logits_va = 0;
    uint64_t screen_head_part_va = 0, screen_head_bar_va = 0;
    // step 2 value arena (core/vm_dataflow.hpp): the token stream $x, the residual $res, the head's logits
    uint64_t values = 0, values_bytes = 0, x_va = 0, res_va = 0, logits_va = 0;
    uint64_t hnx_va = 0;  // DFly2 tap: FP32 h_nextn ("!hnx", VJ_DFLY2 only), M=1 values; batch row m via batch_values
    // DFly2-B6 drafter tap (core/dfly2_drafter.hpp). mla_caches is filled at setup for every MLA layer with the FP16
    // latent / rope-key cache pair the target's attention writes (positions 0..ctx-1); dfly2 is only filled when
    // VJ_DFLY2 / VJ_DFLY2_PATH armed the tap, so both stay empty/zero for every other model and every other run.
    std::vector<std::pair<uint64_t, uint64_t>> mla_caches;
    // true once this rank uploaded an attn_kv_a_mqa image with de-interleaved rope rows (adjacent rotary pairs on disk,
    // Dims::rope_interleaved): every rot_key_cache row then holds [k0 k2 .. k62 | k1 k3 .. k63] (split-half RoPE),
    // not the adjacent-pair order an external reader (the DFly2 drafter) expects.
    bool mla_rot_split_half = false;
    struct Dfly2Tap {
        std::array<uint64_t, 3> lat{}, rot{};  // kv_layers[0..2] of the drafter's config.json
        uint64_t hc_lat = 0, hc_rot = 0;       // its hidden-correction source layer (config.hc_kv_layer())
        uint32_t hidden = 0;                   // d_model: the FP32 element count of one "!hnx" row
        bool ready = false;                    // every pointer above resolved; the drafter may propose
    } dfly2;
    // gated hyper-connection plans (core/vm_lower_qwen4exp.hpp): the hc-wide streams $hc and the PLE rows $pe
    uint64_t hc_va = 0, pe_va = 0;
    uint64_t dspark_seed_va = 0, dspark_did0_va = 0, dspark_rows_va = 0;
    std::vector<uint64_t> dspark_ids, dspark_confidence;
    uint32_t dspark_bar_sense = 0, dspark_head_sense = 0;
    std::vector<uint8_t> dspark_ar_modes;  // bitmask of filtered modes that use each AllReduce descriptor
    struct DsparkReplay {
        std::vector<kfd::TokenLaunch> launches;  // standalone arguments point into stable standalone_args
        std::vector<uint8_t> args;
        std::vector<size_t> indices, vm_words, positions;
        std::vector<std::pair<size_t, size_t>> grids;  // {grid patch index, cached launch index}
    } dspark_replay;
    struct DsparkLoop {
        struct Layer {
            size_t attention = 0;  // replay dispatch index
            size_t quant = 0, dense = 0, norm = 0, store = 0;  // bound launch indices
            uint64_t window = 0, scratch = 0;
        };
        std::vector<Layer> layers;
        std::vector<size_t> heads;  // bound argmax launches (base+bias)
        std::vector<uint64_t> hidden;  // pinned block outputs: 3 (legacy) or 5 (M12)
    } dspark_loop;
    uint64_t dspark_readback_va = 0;
    uint64_t dspark_base0_va = 0, dspark_bias0_va = 0; // live through sampled proposal readback
    bool dspark_v3_readback = false;
    std::vector<size_t> dspark_v4_absorbed; // plan indices folded into another proposal packet
    uint64_t dspark_rx = 0; // dedicated FP16 double bank, five-row pitch
    WeightRec dspark_compact_head;
    uint64_t dspark_rowmap_va = 0;
    std::vector<uint32_t> dspark_domain; // rank 0: global sorted draft IDs, for rejection diagnostics only
    std::map<uint32_t, ds41rows::CircularWrite> ds41_undo;  // plan launch -> circular destination
    ds41rows::Layout ds41_verify_layout;  // disjoint verify-only offsets keyed by launch and qualified value
    // VJ_DS41_VERIFY_ZERO_HOST=1 scratch: compact raw-upload staging decoded by the seed_q8 /
    // engram_raw kernels before the verify sequence reads them.
    uint64_t ds41_seed_src_va = 0, ds41_seed_src_bytes = 0;
    uint64_t ds41_engram_raw_va = 0, ds41_engram_raw_bytes = 0, ds41_engram_raw_stride = 0;
    uint64_t premix0_va = 0;  // DS41 identity pre-mix seed inside `values`; reset_sequence() zeroes the arena and seeds it again
    // Post-head-norm trunk hidden the embedded-MTP drafter's hnorm expects as its input (llama.cpp h_nextn:
    // bailingmoe3.cpp graph -> cb(cur, "h_nextn") right AFTER build_norm(inpL, model.output_norm), consumed by
    // graph_mtp's build_norm(inp->h, layer.nextn.hnorm)). 0 when the plan has no such value.
    uint64_t h_nextn_va = 0;
    uint64_t bar = 0, bar_bytes = 0;  // grid barrier slots (kBarrierSlotBytes each), zeroed on sequence reset
    uint32_t bar_sense = 0;           // alternating barrier sense (1 <-> 2) avoids per-token bar zeroing upload
    bool bar_primed = false;          // the arena sense was zeroed once; later resets must NOT re-zero it (see reset_sequence)
    bool has_device_argmax = false;   // true when head launch runs ReduceArgmax into IoBlock::next
    bool has_device_tropical_argmax = false;  // true when straight LM head reduces 8-byte ArgmaxPair over BAR0
    bool head_sharded = false;        // true when output.weight is row-sharded across TP ranks
    uint64_t head_row0 = 0;           // global vocab row offset of this rank's LM-head shard
    std::vector<vmar::ArTileDesc> ar_host;  // AllReduce tile descriptors (epoch rewritten per token)
    // Pre-built per-token patch list: the VA of each ar_host entry's epoch word, so a step writes only the value
    // (no offset arithmetic per descriptor per token).
    std::vector<uint64_t> ar_epoch_dst;
    // Parallel to ar_host: for an AllReduce descriptor that a kernel carries *by value* (vj_ling_kda_post_q8), the VA
    // of the epoch word inside its kernarg struct. 0 = the plan patches only ar_epoch_dst[i]. Both words must hold the
    // same epoch, or the tile flags of that dispatch never match.
    std::vector<uint64_t> ar_epoch_mirror;
    // Parallel to ar_host: the host copy of that by-value struct -- (index into *standalone_args, byte offset of the
    // epoch word), {SIZE_MAX, 0} = none. The KFD backend enqueues TokenLaunch::direct_kernarg (these host bytes), not
    // the device copy, so the per-token epoch must land here too.
    std::vector<std::pair<size_t, uint32_t>> ar_epoch_mirror_host;
    // Launches whose work-groups hand data to each other under an epoch flag of their own (vj_ling_ffn_pre_gu_*): where
    // the epoch word lives in the device kernarg copy and in (*standalone_args)[args]. Rewritten every token.
    struct HandoffPatch {
        uint64_t device_va = 0;
        size_t args = 0;
        uint32_t offset = 0;
    };
    std::vector<HandoffPatch> handoff_patch;
    uint32_t handoff_epoch = 0;  // counts tokens, never 0, never reset (the flags are compared for equality)
    // Straight-line W4 MLA kernels read the token position from their by-value struct (phases B / C). Same
    // host + device copy contract as handoff_patch, but carrying the position itself (patched every token).
    struct PosPatch {
        uint64_t device_va = 0;
        size_t args = 0;
        uint32_t offset = 0;
    };
    std::vector<PosPatch> pos_patch;
    uint64_t ar_va = 0;
    uint32_t epoch = 0;
    uint32_t logits_n = 0;
    uint64_t head_rescan_scratch = 0; // lazy, private IDs + FP32 scores; never alias head.part
    uint64_t weight_bytes = 0, hot_bytes = 0, uploaded_bytes = 0, upload_chunks = 0;
    std::vector<WeightRec> weights;  // in artifact tensor order (bookkeeping only; binding is by name)
    uint32_t bound_gemvs = 0;        // GEMV descriptors resolved by canonical name
    // Per-sequence device regions, zeroed at position 0 of every request (warm --sweep runs and serve requests
    // start from the same state as a fresh process). KV / recurrent state join this list when they are allocated.
    std::vector<std::pair<uint64_t, uint64_t>> seq_regions;        // (va, single_slot_bytes)
    // Single-copy DS4.1 host prefix-cache/window-replay state map (core/prefix_cache_12g). Recorded once per rank
    // from the csa_alloc() sites: persistent per-sequence KV regions only (win[L], cmp[S], ikey[S], pool[S]).
    // Every rank holds the same list in the same order and the same replicated bytes; on a cache hit the engine
    // downloads ONE host copy from rank 0 and uploads it to all ranks with Backend::upload_many_same().
    struct PrefixKvRegion {
        uint64_t va = 0, bytes = 0;
        uint32_t layer = 0, ratio = 1, row_stride = 0, win_slots = 0;
        uint8_t kind = 0;  // prefix12g::RegionKind
    };
    std::vector<PrefixKvRegion> prefix_kv_regions;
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
    std::map<std::string, uint64_t> ling_verify_k;  // VEGAJET_LING_VERIFY: vmling::verify_kernel_names() that are loaded
    std::map<std::string, uint64_t> ds41_verify_k;  // VEGAJET_DS41_VERIFY: vj_verify_{gu,down,dense_tile}_{m4,m6} kernel objects
    uint64_t ds41_g37_generation = UINT64_MAX;       // unbound unless M12 paired GU was resolved
    bool ds41_verify = false;                        // this rank armed the DS41 M=2..6 batched verify pass
    bool ds41_verify_reg_tile = false;               // VJ_DS41_VERIFY_REG_TILE=1: dense trunk projections use vj_verify_dense_tile
    uint64_t ds41_verify_onepass_count = 0;          // VJ_DS41_VERIFY_ROUTER_ONEPASS=1 self-resetting arrival word
    vmds41::VerifyDense ds41_verify_dense = vmds41::VerifyDense::Off; // V3 > V2 > legacy tile
    std::map<uint64_t, uint64_t> value_sizes;        // value-arena base VA -> per-token bytes (DS41 verify rebasing)
    std::map<uint64_t, std::pair<uint64_t, uint64_t>> recurrent_snap_map;  // live_va -> {snap_base_va, slot_bytes}
    struct BatchKernels {
        uint64_t gemm_q8 = 0, gemm_q4 = 0, gemm_w4a8 = 0, gemm_f32 = 0;
        uint64_t gemm_q8_lds = 0, gemm_w4a8_lds = 0, gemm_w4a4_lds = 0;
        uint64_t grouped_moe_q8_lds = 0, grouped_moe_q4_lds = 0;
        uint64_t evict_moe_q4 = 0, evict_moe_q8 = 0;
        uint64_t quant_batch = 0, batch_rms_q8 = 0, batch_gdn = 0, batch_fa2 = 0;
        uint64_t ar_res_rms_q8 = 0, qk_rope = 0, kv_store = 0, router_topk = 0;
        uint64_t moe_q8 = 0, moe_q4 = 0, act_mul_q8 = 0, moe_combine = 0, hc_ops = 0, batch_ar = 0, batch_argmax = 0;
        uint64_t ds41_drift_probe = 0;  // optional; absent or non-materialized logits => no relaxed acceptance
        uint64_t ple_gate = 0, ple_conv = 0, mtp_fuse = 0, memcpy_u32 = 0;
        // VJ_BAR0_AR_BATCH=1: one launch, all M tokens, 8-rows-per-lane BAR0 AllReduce (vj_vm_bar0_ar_batch.hsaco).
        // Deliberately absent from ready(): a build without the code object keeps vj_vm_batch_ar_kernel.
        uint64_t bar0_ar_batch = 0;
        // Eq3 GDN tree pair (vj_vm_spec_ops.hsaco, VEGAJET_EQ3_GDN=1). Deliberately absent from ready(): the tree
        // launches must never gate batch_eligible, or a build without the code object loses the batched path.
        uint64_t gdn_tree_norm = 0, gdn_tree_conv = 0, gdn_tree_verify = 0, gdn_tree_commit = 0;
        // Sidecar 3 batched-prefill optional kernels (vj_prefill_w4a8.hsaco, vj_prefill_seq.hsaco); absent from ready().
        uint64_t prefill_w4a8 = 0, prefill_seq_fa2 = 0, prefill_seq_gdn = 0, prefill_seq_gdn_normq = 0;
        // VJ_HY4_BATCH_PREFILL / VJ_HY4_BATCH_VERIFY: batched BF16-image GemvF32 (the PW-06 router); absent from
        // ready(). Without it a Bf16Weights GemvF32 runs through the per-token interpreter fallback instead.
        uint64_t gemm_bf16 = 0;
        bool ready() const {
            return gemm_q8 && gemm_q4 && gemm_w4a8 && gemm_f32 && quant_batch && batch_rms_q8 && batch_gdn &&
                   batch_fa2 && ar_res_rms_q8 && qk_rope && kv_store && router_topk && moe_q8 && moe_q4 &&
                   act_mul_q8 && moe_combine && hc_ops && batch_ar && batch_argmax && ple_gate && ple_conv && mtp_fuse;
        }
    } batch_k;
    // Batched M-token prefill/verify scratch arena: every 1-token value at [va, va+bytes) maps to
    // batch_values + (va - values) * batch_M with stride = bytes (DS41 verify uses ds41_verify_layout instead).
    uint64_t batch_values = 0;
    uint32_t batch_M = 0;
    // Wide and verify are mutually exclusive users of batch_values. The scalar
    // isc tail ends at values_bytes; wide tiles start at wide_row_bytes * batch_M.
    uint64_t wide_row_bytes = 0, wide_score_bytes = 0, raw_score_scalar = 0;
    uint32_t verify_pitch = 0;  // zero keeps the legacy batch_M pitch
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
        // vj_vm_head_straight_q4 (Q8 objects only): VJ_Q4_DOT8 output.weight rows; optional, not part of ready()
        uint64_t head_q4 = 0;
        // vj_vm_head_straight_b32 (Q8 objects only): VJ_Q8_DP4A rows in the bytecode fast gemv_q8 fmaf order, the
        // bailingmoe3 head (VJ_LING_STRAIGHT_HEAD); optional, not part of ready()
        uint64_t head_b32 = 0;
        bool ready() const { return ple && gdn && gqa && moe && moe_tp && head; }
    } straight_k;
    uint64_t straight_desc_va = 0;
    std::vector<uint8_t> straight_desc_host;
    std::vector<uint64_t> straight_pos_offs;  // byte offsets of GqaStraightDesc::pos in straight_desc_host
    // M=1 dispatch index -> plan launch index after the straight-line rewrite (a split head adds a dispatch, so the
    // two stop being equal at the head); empty = identity
    std::vector<uint32_t> launch_plan_li;
    std::vector<uint8_t> launch_is_straight;  // 1 = straight-line launch (offset 8 = pos, offset 12 = (epoch<<2)|sense)
                                              // 2 = straight LM head whose BAR0 argmax needs this token's AR epoch
                                              //     even when straight_all_ar is false (Hy4 split head)
    uint32_t head_dispatches = 1;             // trailing dispatches that belong to the plan's head launch (skip_head)
    uint32_t straight_launches_matched = 0;
    bool straight_all_attn = false;
    bool straight_all_ar = false;
    uint64_t verify_prog_va = 0, verify_side_va = 0, verify_meta_va = 0;
    std::vector<BatchDispatch> verify_dispatches;
    bool verify_eligible = false;
    bool batch_eligible = false;
    uint64_t batch_ar_va = 0;
    uint64_t batch_arb_va = 0; // 2 x ar_host.size() ArBatchDesc slots, 256 B apart (only with VJ_BAR0_AR_BATCH=1)
    uint64_t batch_toks_va = 0;
    // ---- large-M prefill suite (VJ_FAST_PREFILL, core/fast_prefill_suite.hpp) --------------------------------------
    // `fast_kernels` holds the kernel objects the loaded code objects actually export; an empty vector means the
    // lever is off or a symbol is missing, and every phase then keeps its M = 1 path. The lever is deliberately
    // absent from BatchKernels::ready(): a build without these objects must not lose batching. VJ_BAR0_AR_BATCH is
    // not part of it -- that lever stays owned by batch_arb_va above, which uses the M = 1 wire protocol.
    struct FastKernel { const char* symbol; uint64_t object; };
    std::vector<FastKernel> fast_kernels;
    uint64_t fast_desc_va = 0, fast_desc_bytes = 0;  // per-chunk descriptor staging (device, 256 B slots)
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
    // ---- per-row draft pass (r0.mtp for a nextn block the batched op kernels cannot describe) -----------------------
    // MlaAbsorb / LatentAttention have no batched op kernel and a group-limited router is a standalone launch with no
    // op-desc form, so such a block (bailingmoe3's blk.42: one absorbed-MLA + MoE layer) is drafted one row at a time
    // through each launch's own M = 1 interpreter kernel -- the code objects the token path already dispatches. Rows
    // share one value arena and a grid barrier separates them; serial_prog_va / serial_side_va hold one copy per row so
    // the per-row position patches of a single queued call never race each other.
    struct SerialLaunch {
        uint32_t first = 0, count = 0;  // op window inside one row's program copy
        uint64_t ko = 0;                // interpreter kernel object
        bool router = false;            // vj_ling_group_router_top8_kernel: kernargs come from the op's MoeRouterTopK
    };
    bool serial_rows = false;
    uint32_t serial_nops = 0, serial_side_bytes = 0;
    mutable uint32_t serial_sense = 0;
    uint64_t serial_prog_va = 0, serial_side_va = 0, serial_next_va = 0, serial_zero_va = 0;
    uint32_t serial_res_off = 0, serial_res_elems = 0;  // $res inside `values` (cleared before every draft row)
    std::vector<SerialLaunch> serial_launches;
    std::shared_ptr<std::vector<vm::VjVmOpDesc>> serial_prog_host;  // template; side ptr0 kept as a byte offset
    std::shared_ptr<std::vector<uint8_t>> serial_side_host;         // side blob template; positions unset
    struct Dyn {
        uint8_t side;
        uint32_t off;
        uint8_t kind;  // 0 pos, 1 pos+1, 2 ceil((pos+1)/arg), 3 pos/arg
        uint32_t arg;
        uint8_t dspark_modes = 0xff;
    };
    std::vector<Dyn> dyn;
    std::vector<uint64_t> engram_rows, engram_valid;  // per Engram layer: host-gathered rows [n_cols][hd], validity
    // ---- iHC MLA hybrid batch (VJ_HY4_BATCH_PREFILL=1 / VJ_HY4_BATCH_VERIFY=1; vm_engine.cpp hy4_fb_*) ----------------
    // The weight-streaming dense GEMVs run as batched M-token GEMMs; every other op runs through the launch's own M=1
    // interpreter kernel on per-token copies of its descriptor (value pointers rebased to token m's slot of the
    // batch arena, position words set to pos0 + m). Off (all vectors empty) unless one of the two variables is set.
    bool hy4_hybrid = false, hy4_prefill = false, hy4_verify = false;
    // Maximum rows of one batched verify pass (M = 2..hybrid_verify_rows). DS4.1 fast prefill can share
    // the hybrid batch arena with a larger chunk width (batch_M), but the separated verify kernels reject
    // M > 6: verify stays capped at VEGAJET_DS41_VERIFY (2..6) / VEGAJET_LING_VERIFY. 0 = verify off.
    uint32_t hybrid_verify_rows = 0;
    // VJ_HY4_FAST_BATCH=1: the Opus AC M = 2..8 straight-line kernels replace the segments of this program they
    // reproduce exactly (core/hy4_fast_batch.cpp). Empty == off, and every unmatched op keeps the per-token path.
    hy4f::Plan hy4_fast;
    uint64_t act_bytes = 0;                                          // s.act scratch span (never shared by token copies)
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> op_spans;  // per prog_host op: dataflow values {va, bytes}
    std::vector<uint8_t> op_fb;                                      // per prog_host op: 1 = per-token fallback
    std::vector<uint32_t> op_launch;                                 // per prog_host op: plan launch index
    std::vector<uint64_t> fb_kernel;                                 // per launch: generic M=1 kernel object
    std::vector<uint32_t> fb_grid;                                   // per launch: its grid_x
    std::vector<uint8_t> fb_interp;                                  // per launch: 1 = VJ_VM_LOOP interpreter kernel
    std::map<uint32_t, std::pair<uint8_t, uint32_t>> side_dyn;      // side-plane offset -> Dyn {kind, arg}
    uint64_t fb_prog_va = 0, fb_prog_cap = 0, fb_side_va = 0, fb_side_cap = 0, fb_bar_va = 0;
    uint32_t fb_epoch = 3;                                           // fallback grid-barrier sense, never 0 / 1 / 2
    static constexpr uint32_t kFbBarSlots = 16;
    uint64_t eng_desc_va = 0;                                        // EngramDesc array (one per Engram layer)
    std::vector<vm::EngramDesc> eng_descs_host;
    std::vector<uint64_t> engram_rows_batch, engram_valid_batch;     // per Engram layer: [batch_M] token slots
    std::vector<kfd::TokenLaunch> launches;
    // Standalone dispatches (vmplan::is_standalone: bailingmoe3 KDA / grouped router / K-quant experts), one per such
    // plan launch, in plan order: the packed by-value struct (core/vm_ling_dispatch.hpp) and its device copy.
    // TokenLaunch::direct_kernarg points into `args` of the shared buffer, so copies of this RankState stay valid.
    struct StandaloneDispatch {
        size_t launch = 0;     // plan launch index
        int32_t layer = -1;
        std::string symbol, object;
        uint32_t grid_x = 0, grid_y = 1, wg_x = 0, kernarg_bytes = 0;
        uint64_t kernarg_va = 0;  // device copy: struct + v5 implicit block
        uint64_t kernel_object = 0;  // loaded code-object kernel descriptor VA
        std::vector<std::pair<uint64_t, uint64_t>> value_spans;  // {VA, per-token bytes} of this launch's operands
        // BAR0 collective metadata (core/vj_preflight_guards.hpp): 0 tiles = not a BAR0 collective.
        uint32_t bar0_ar_tiles = 0;       // AllReduce tile count for the M=1 by-value descriptor
        uint32_t bar0_epoch_off = 0;      // byte offset of the AR epoch (or tropical mailbox/handoff epoch) in args
        uint64_t bar0_va = 0;             // primary operand / mailbox VA (non-zero preflight requirement)
        uint8_t bar0_tropical = 0;        // BAR0 8-byte tropical argmax mailbox (epoch is the handoff epoch)
        size_t csa_ultra_patch = SIZE_MAX;  // position switch index for per-token prefill and verify copies
    };
    std::vector<StandaloneDispatch> standalone;
    std::shared_ptr<std::vector<std::vector<uint8_t>>> standalone_args;
    // VJ_DS41_FAST_PREFILL=1: opt-in M = 2..64 chunked batched prefill over the DS41 standalone plan.
    // The M = 1 decode path never reads these fields; every dispatch/descriptor is built in prefill_chunk_ds41.
    bool ds41_prefill = false;
    uint32_t ds41_prefill_max_M = 0;  // requested fast-prefill chunk cap (batch_M may be larger for shared verify)
    uint32_t ds41_moe_dim = 0, ds41_moe_inter = 0, ds41_moe_drows = 0, ds41_moe_experts = 0;
    uint32_t ds41_moe_routed_k = 0, ds41_moe_top_k = 0, ds41_moe_nb = 0;
    float ds41_moe_limit = 0.0f;
    uint64_t ds41_moe_csr_va = 0, ds41_moe_csr_bytes = 0;
    uint64_t ds41_moe_act_va = 0, ds41_moe_act_bytes = 0;
    uint64_t ds41_moe_prep_va = 0, ds41_moe_prep_bytes = 0;
    uint64_t ds41_moe_ar_va = 0;
    // VJ_DS41_FAST_PREFILL=1 x scalar raw M=1 decode: the decode plan folds the scalar SOL / raw-mega / attn-chain
    // launches into M=1-only kernels.  The prefill walker expands those launches into their component dispatches
    // (saved here at bind time from the same bound operands) so the decode plan stays byte-for-byte the scalar one.
    struct Ds41PrefillSplitPart {
        uint64_t kernel_object = 0;
        uint32_t grid_x = 0, grid_y = 1, grid_z = 1, wg_x = 0;
        std::vector<uint8_t> args;  // scalar token-0 by-value kernarg template
        std::vector<std::pair<uint64_t, uint64_t>> spans;  // value-arena operand spans for per-token rebasing
        bool token_rebase = true;
        bool bar0 = false;
        uint32_t bar0_tiles = 0;
        uint64_t bar0_va = 0;
        uint32_t epoch_off = UINT32_MAX;  // by-value epoch word patched per token (bar0 part)
        bool has_router_table = false;  // sol_mega: args[router_off] points at the per-token router args table
        uint32_t router_off = 0;
        std::vector<uint8_t> router_args;
        uint32_t pos_prefix_sub = 0;  // subtract from pos_patches offsets (attn_chain ring sub-dispatch)
        bool q4_batch = false;        // TrunkGemvBArgs run through the batched W4A4 GEMM
        // Wide (VJ_DS41_BATCH_TRUNK=1, M>=2) batched decomposition descriptors.  A non-empty
        // batch_tag marks a part consumed by the batched emitter (ds41pf::project tag, or the
        // synthetic raw_mega boundary/router components); `args` is the scalar token-0 template
        // and `spans` are its scalar value-arena operand spans (the same layout the decode plan
        // bound), so ds41pf::Rows rebases every token slot without changing the M=1 plan.
        std::string batch_tag;
    };
    struct Ds41PrefillSplit {
        bool consume_standalone = true;
        size_t launch = SIZE_MAX;
        std::string kind;
        std::vector<Ds41PrefillSplitPart> parts;       // exact per-token components (!wide_trunk)
        std::vector<Ds41PrefillSplitPart> wide_parts;  // M-token batched components (wide_trunk)
    };
    std::map<size_t, Ds41PrefillSplit> ds41_prefill_split;
    uint64_t ds41_trunk_split_va = 0, ds41_trunk_split_bytes = 0;  // Dual Split-K partials + arrival counters (zeroed)
    uint64_t ds41_woa_ko[4] = {0, 0, 0, 0};        // native-FP8 olora_wo_a_fp8_kernel MT = 1 / 2 / 4 / 8
    // External router output scratch: per-layer allocation base and byte capacity on this rank.
    std::map<int32_t, std::pair<uint64_t, uint64_t>> ds41_keff_scratch;
    // Opt-in VJ_DS41_MOE_EP3=1 (Hybrid TP3-Attention / EP3-MoE): each rank owns the rotated contiguous
    // expert range [e0, e0+count) at full unsharded I=2304. `total` is the global router width.
    struct Ds41Ep3Layer {
        uint32_t e0 = 0;
        uint32_t count = 0;
        uint32_t total = 0;
        bool matches(const Ds41Ep3Layer& source, const WeightRec& src, const WeightRec& rec) const {
            return source.e0==e0 && source.count==count && source.total==total &&
                   src.experts==rec.experts && rec.experts==count && src.split==rec.split &&
                   src.expert_w_stride==rec.expert_w_stride && src.expert_s_stride==rec.expert_s_stride;
        }
    };
    uint64_t ds41_ep3_scratch = 0; // ep3::Scratch::bytes, shared only with the serialized raw view
    std::map<int32_t, Ds41Ep3Layer> ds41_ep3_layers;  // layer -> rank-owned expert metadata
    uint64_t ds41_verify_arrivals = 0;         // rank-local, one self-resetting u32 per verify row
    uint64_t ds41_verify_route_trace = 0;      // bench only: router ids per layer (VJ_DS41_VERIFY_SEQ_DUMP)
    uint64_t ds41_verify_shared_mega = 0;      // counter + gate/up exchange of vj_ds41_fitq_shared_mega (VJ_DS41_VERIFY_SHARED_MEGA)
    uint64_t ds41_verify_collapse_sync = 0;    // rank-local vjphase 16 B sync block (VJ_DS41_VERIFY_LAUNCH_COLLAPSE)
    uint64_t ds41_verify_trunk_mega_sync = 0;  // isolated, self-resetting last-arriver counter
    uint64_t ds41_verify_engram_rx_bytes = 0; // dedicated tail at rx + rx_bytes, before draft/boundary banks
    uint64_t ds41_verify_boundary_rx = 0;      // tail reservation in this rank's peer RX slice
    uint64_t ds41_verify_boundary_rx_bytes = 0; // actual reservation, not the current request
    uint64_t ds41_verify_boundary_scratch = 0; // rank-local join + per-row mix scratch
    uint64_t ds41_verify_split_scratch = 0;    // overwritten by the split tile/row producers
    uint64_t ds41_woa_w4_verify_ko = 0;           // W4 weight-once verify, M=2..6
    uint64_t ds41_verify_v3_scratch = 0;          // rank-local; reused by barrier-ordered prep + consume pairs
    uint64_t ds41_verify_v3_scratch_bytes = 0;
    uint64_t ds41_verify_arena_bytes = 0;  // batch setup through successful verify probe (includes shared prefill if armed)
    uint64_t ds41_verify_commit_va = 0;           // AcceptMoE f32[M] commitment weights (VJ_DS41_ACCEPTMOE=1)
    uint64_t ds41_woa_bf16_ko[4] = {0, 0, 0, 0};   // bf16 olora_wo_a_kernel MT = 1 / 2 / 4 / 8
    std::map<int32_t, uint64_t> ds41_fr_va;        // layer -> fp32 FFN norm value VA
    std::map<int32_t, uint64_t> ds41_fo_va;        // layer -> fp32 FFN output value VA
    std::map<int32_t, uint64_t> ds41_router_ids_va, ds41_router_wt_va;
    std::map<int32_t, uint32_t> ds41_router_topk;
    // Per-token copies of single-buffer causal state (CSA sel[512] i32 and optional candidate mask):
    // original state VA -> total bytes for one token, and original VA -> token-0 base of the [M] copy.
    std::map<uint64_t, std::pair<int32_t, uint64_t>> ds41_tok_state;
    std::map<uint64_t, uint64_t> ds41_tok_state_va;
    // By-value kernarg words that follow the token position (DS41 ring write start_pos, candidate length): patched into
    // `standalone_args[arg]` at `offset` before every token (kind 0: pos, kind 1: (pos + 1) / div).
    // kind 0: pos, 1: (pos + 1) / div, 2: pos + 1 - div (u32, wraps on the steps no group completes: those writes are never read),
    // 3: the 64-bit pointer base + (pos / div) * stride (the compressed / index-key row of the group this token is in).
    struct Ds41PosPatch { size_t arg = 0; uint32_t offset = 0; uint32_t kind = 0; uint32_t div = 1; uint64_t base = 0, stride = 0; };
    uint64_t csa_status_va = 0;                            // csa_attn status word (non-zero: a bad shape reached the kernel)
    uint64_t ds41_verify_csa_scratch = 0;                   // per-rank batched Split-KV partials, reused by each layer
    uint32_t ds41_mla_counter_rows = 0;                    // zero unless a fixed counter tail was initialized
    uint64_t ds41_slot_csa_ws = 0;                          // VJ_DS41_MULTISLOT_BATCH_OPT: M * kSplitWsBytes per-row Split-KV workspace
    // W88 tree verify (VJ_DS41_VERIFY_TREE=1, default 0): per-rank branch scratch and the winning-path commit
    // table (core/ds41_verify_tree.hpp). Allocated at bind time only when the env is set; `ready` false keeps every
    // step on linear verify.
    struct Ds41Tree {
        bool ready = false;
        uint32_t rows = 0;  // physical branch scratch capacity bound on this rank
        uint64_t k_rope = 0, k_csa = 0, k_reduce = 0, k_pool = 0, k_fp4 = 0, k_score = 0, k_select = 0, k_commit = 0;
        uint64_t k_mx4_write = 0, k_mx4_score = 0;
        std::vector<vjds41tree::CommitEntry> commits;  // one per live cache (window/pool rings, cmp/ikey rows, DSpark ring)
        std::map<uint64_t, size_t> by_live;            // live base VA -> commits index
        uint64_t commit_table_va = 0;                  // device copy of `commits`
        uint64_t gather_va = 0;                        // pool completion staging [kMaxRows][ratio<=4][2*dim] f32
        uint64_t scratch_bytes = 0;                    // total VRAM taken by this rank for the tree (report)
        const vjds41tree::CommitEntry* find(uint64_t live) const {
            const auto it = by_live.find(live);
            return it == by_live.end() ? nullptr : &commits[it->second];
        }
    } ds41_tree;
    uint32_t dspark_tree_twins = 0;  // W88: Markov steps bound to the tree twins (2 = b1 and b2 are produced)
    uint64_t dspark_tree_b_va = 0;  // packed after confidence: two words, three for M12
    bool dspark_prose_tree = false; // bound second word is runner-up after a1, not W88 Markov(b1)
    uint64_t csa_splitkv_ws = 0;                           // VJ_DS41_CSA_SPLITKV=1: per-rank 954,368 B Split-KV MLA workspace (0 when off)
    // VJ_DS41_GPU_KAPATCH=1: per-rank scratch; ring and typed seed bindings are per submission.
    // Filled in setup_replica() on the KFD backend; 0 on mocks/backends without the code object (host readback fallback).
    uint32_t ds41_kapatch_rank = UINT32_MAX;
    uint32_t ds41_kapatch_epoch = 0; // never recycle an epoch on the same status allocation
    uint64_t ds41_kapatch_ko = 0;
    uint64_t ds41_kapatch_status_va = 0;
    uint64_t ds41_kapatch_tok_va = 0;
    // VJ_DS41_SCRATCH_ALIAS=1: non-overlapping temporary workspaces aliased onto shared host allocations;
    // the counter is the exact VRAM saved per rank for the loaded plan (0 when the toggle is off).
    bool scratch_alias = false;
    uint64_t scratch_alias_saved_bytes = 0;
    std::vector<std::pair<int32_t, uint64_t>> ds41_en_va;  // Engram layer -> this rank's $en<layer> value (host-written per token)
    uint64_t ds41_en_host_bytes = 0; // smallest proven phase-zero Engram value on this rank
    std::vector<Ds41PosPatch> pos_patches;
    // csa_attn split-KV launches whose grid_x shrinks to 64 WGs on small positions (pos < pos_cut).
    struct Ds41GridPatch {
        uint32_t launch = 0, standalone = 0, grid_lo = 0, grid_hi = 0, pos_cut = 0;
        uint64_t ultra_ko = 0, baseline_ko = 0;  // optional same-ABI CSA kernel switch at pos_cut
        bool csa_fast = false, sol_csa = false;
        uint32_t score_ratio = 0; // ordinary raw score: grid_hi holds the immutable capacity grid
        bool sol_csa_v2 = false;
        uint32_t grid_at(uint32_t pos) const { return pos < pos_cut ? grid_lo : grid_hi; }
        uint64_t kernel_at(uint32_t pos) const { return pos < pos_cut ? ultra_ko : baseline_ko; }
    };
    std::vector<Ds41GridPatch> grid_patches;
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
        // FP32 pre-norm gammas the fuse kernel applies before hnorm() (vj_vm_mtp_fuse_kernel hpre): the trunk's
        // output_norm for a trunk hidden that is the FP32 final residual (RankState::h_nextn_va), the draft block's
        // own layer_output_norm (shared_head_norm) for a chained hidden (chain_h_va). 0 = the hidden is already the
        // post-norm h_nextn.
        uint64_t trunk_hpre_va = 0, chain_hpre_va = 0;
        // The block's own post-head-norm hidden ("hn" of the draft block: llama.cpp graph_mtp's t_h_nextn, which
        // the next chained draft step consumes as hnorm's input). A per-row draft shares one arena, so this slot
        // holds the last row's row -- exactly the row a chained M = 1 step needs.
        uint64_t chain_h_va = 0;
        uint64_t full_out_w_va = 0, full_out_s_va = 0;  // full-vocab output.weight on rank 0 when trunk head is sharded
        uint32_t full_out_rows = 0, full_out_cols = 0;
        uint32_t head_gemv_op_idx = 0;  // op index of output.weight GEMV in st->prog_host (for 3-way sharded tropical head)
        uint64_t head_hcq_va = 0, head_hcs_va = 0;  // Q8 activation + scales feeding output.weight
        // Rank-0 fast-draft solo LM head (VEGAJET_MTP_SHORTLIST): the whole compact shortlist lives contiguously on
        // rank 0 so one head launch scores every row in the same batch as the blk.<nextn> layer. It reads the Q8_1
        // activation (hn, hs) straight from the draft arena slot the headnorm kernel writes, and needs no peer
        // mailboxes (tp_n = 0): one submit_batch_dispatches + one wait + one 64 B IoBlock download per draft token.
        uint64_t solo_head_desc_va = 0;
        uint32_t solo_head_sense = 0;
        uint32_t solo_head_vocab = 0;
        // Optional VEGAJET_MTP_SHORTLIST compact draft head: head_row_to_token maps the global shortlist row id
        // returned by the tropical head kernel (row0 + local row) back to the full vocabulary token id.
        bool head_shortlist = false;
        std::vector<int32_t> head_row_to_token;
        // Zero-Tax suffix catch-up storage: one hidden row (hid_bytes) per MTP row slot of the deferred suffix
        // window, so suffix-only cycles run no blk.42 passes and the next neural draft syncs the KV rows first.
        uint64_t catchup_hid_va = 0;
        uint32_t catchup_hid_bytes = 0;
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

struct BatchJob : ds41slots::JobMailbox {
    std::function<bool()> should_cancel;
    bool stopped() const noexcept {
        try { return cancelled || (should_cancel && should_cancel()); }
        catch (...) { return true; }
    }
    std::vector<int32_t> prompt;
    int32_t max_tokens = 1;
    serve::TokenSink sink;
    serve::GenerateResult res;
};

struct RawTokenReplay;
struct DualSeedReplay;
struct Replica {
    // The request lock and all persistent state belong to the outer replica. The scalar
    // view owns its descriptors, scratch, replay and barrier senses, never a second model.
    std::unique_ptr<Replica> raw_view;
    Replica* raw_owner = nullptr;
    std::shared_ptr<DualSeedReplay> raw_seed;
    std::map<std::string, std::string> folded_weights;  // weight -> gamma, after any upload rollback
    vmds41::EngramStage engram_stage;
    std::shared_ptr<RawTokenReplay> raw_replay;
    std::vector<uint32_t> ranks;  // backend ranks
    std::vector<RankState> st;
    std::vector<int32_t> history;  // tokens of the current sequence (slot 0, Engram / PLE n-gram hash)
    sampling::CommittedLoopGuard* loop_guard = nullptr;  // request-local; protected by mu
    class ScalarHeadRescan* head_rescan = nullptr;       // same lifetime, only on the active scalar view
    bool last_verify_batched = false;  // step_batch: true = batched verify (per-row values), false = serial step()
    // Physical batch row that predicted the last bonus (linear verify: the accepted count; tree verify: the winning
    // path's deepest row). Taps of "the row at pos0 + acc" read this row.
    uint32_t last_verify_row = 0;
    // W88 tree verify evidence of the last batched DS41 verify pass (tokens in physical row order + topology; anc
    // == 0 for a linear chain). Host bookkeeping only; tests and traces read it.
    std::vector<int32_t> last_verify_toks;
    uint64_t last_verify_anc = 0;
    uint64_t tree_steps = 0, tree_fallbacks = 0, tree_branch_b = 0;  // W88 counters
    // W88: DSpark branch B {b1, b2} for the NEXT step_batch (VJ_DS41_VERIFY_TREE=1 only; consumed and reset there).
    std::array<int32_t, 2> tree_b{{-1, -1}};
    ds41tree::Tree prose_proposal; // mutually exclusive with tree_b; consumed once at step_batch entry
    struct DsparkWindow {
        uint32_t end = 0;  // exclusive end of the contiguous, committed window (0 = not seeded)
        int32_t consumed = -1, predicted = -1;
        bool ready(uint32_t pos) const { return pos > 0 && end == pos && predicted >= 0; }
        uint32_t anchor_flags(uint32_t pos) const {
            return pos && end == pos ? prefix12g::kAnchorDsparkSeeded : 0u;
        }
        // Publish only after target writes and any undo have drained. A gap
        // in the ring cannot be repaired by publishing just its newest tap.
        DsparkWindow committed(uint32_t pos, uint32_t rows, int32_t last, int32_t bonus) const {
            if (!rows || (pos && end != pos)) return {};
            return {pos + rows, last, bonus};
        }
    } dspark_window;
    // Which positions the persistent KV state really holds. Every pass reports here; a save point is refused unless the last 128
    // positions went through all layers in one run (window rings, pools, last hidden row) and no compressed row is missing.
    // Fail closed: a pass that reports nothing leaves `end` behind and the save is refused.
    struct KvCover {
        uint32_t from = 0, end = 0;  // full-depth positions [from, end)
        bool holes = false;          // some position < end has no compressed rows
        void full(uint32_t pos, uint32_t n) {
            if (pos > end) holes = true;  // skipped positions
            if (pos > end || pos < from) from = pos;
            end = pos + n;
        }
        // A pass that left out layers. rows_complete: it still wrote every compressed (cmp / ikey) row of [pos, pos + n).
        void partial(uint32_t pos, uint32_t n, bool rows_complete) {
            if (pos > end || !rows_complete) holes = true;
            from = end = pos + n;
        }
        bool rows_ok(uint32_t pos) const { return !holes && end >= pos; }
        bool window_ok(uint32_t pos, uint32_t window = 128) const { return rows_ok(pos) && (from == 0 || from + window <= pos); }
    } kv_cover;
    uint64_t prefix_lineage = 0;  // deepest cached chunk the running sequence stands on (prefix12g::SaveCursor)
    // VJ_DS41_DSPARK_DYN_SHORTLIST=1 (default off, core/dspark_dyn_shortlist.hpp): per-replica prompt-injected
    // compact draft head. Only the swapped rows' compact lm_head / Markov-bias rows and rowmap entries change;
    // the table length, vocabulary and balanced 3-rank stripes are identical to the static 32K image.
    struct DsparkDyn {
        bool enabled = false;
        bool upload_failed = false;  // compact rows may differ across ranks until replica reload
        dspark::DynConfig cfg;
        dspark::DynHistory history;
        dspark::Shortlist base;
        std::vector<uint32_t> slots;
        std::vector<dspark::RowSwap> resident;
        std::vector<uint8_t> present;
        dspark::CachedHead head;
        std::map<std::string, std::vector<uint8_t>> bias_sources;
        std::vector<dspark::CompactTarget> targets;  // references stable bias_sources nodes
        uint64_t last_payload_bytes = 0;
        uint32_t last_swaps = 0;
        double last_host_ms = 0.0;
    } dspark_dyn;
    uint32_t dspark_mri_submissions = 0;
    uint64_t engram_hit_unified_steps = 0;  // M=1 steps whose Engram rows were all host-LRU hits (unified submission)
    int32_t dspark_verify_pred0 = -1;  // first target output in the last verification (trace only)
    struct DsparkProfile {
        bool on = false;
        unsigned long long submissions = 0, candidates = 0, kept = 0, first_matches = 0, accepted = 0;
        unsigned long long dloop_loops = 0, dloop_accepted = 0;
        unsigned long long conf_steps = 0, conf_samples = 0, conf_truncated = 0;
        double conf_sum = 0, conf_survival_sum = 0;
        std::array<unsigned long long, RankState::kMaxVerifySnap + 1> histogram{};
        double build_ms = 0, submit_ms = 0, status_ms = 0, readback_ms = 0, dloop_ms = 0;
        double embed_ms = 0, enqueue_ms = 0; // subsets of build_ms and submit_ms, not additive
    } dspark_profile;
    std::vector<Backend::TokenSubmission> dspark_submissions;
    std::atomic<uint64_t> request_generation{0};  // single-slot lease, advanced only under mu
    std::unique_ptr<phrase::Bank> phrase_bank;   // optional token proposals, also under mu
    std::vector<std::vector<int32_t>> slot_history;  // per-slot token history for continuous batching (slots 0..max_batch_slots-1)
    std::vector<float> ds41_row_scratch;  // reused after upload_all has staged each layer
    // Owner is this replica (and thus one immutable set of plan/VA bindings).
    std::shared_ptr<Ds41VerifyTemplateCache> ds41_verify_templates;
    uint16_t ds41_verify_mri_samples = 0;
    std::vector<uint8_t> emb_raw;  // persistent per-token scratch (zero heap allocs in step())
    std::vector<uint8_t> zero_scratch;  // per-replica zero buffer for fast reset_slot()
    std::vector<float> emb_row, emb_zeros, emb_hc;
    // Size of the per-token staging template (StepUploads' two record lists per rank), counted once from the plan so
    // that no token allocates or grows them. step() fills it on the first call.
    uint32_t stage_tiles = 0, stage_patches = 0;
    bool stage_sized = false;
    bool stage_ling = false;  // plan holds standalone dispatches (bailingmoe3): deferred input batch by default
    std::mutex mu;
    // Continuous batching scheduler (active only when max_batch_slots > 1 && verify_eligible)
    std::mutex sched_mu;
    std::condition_variable sched_cv;
    std::deque<BatchJob*> pending_jobs;
    std::atomic<uint32_t> inflight_jobs{0};
    bool sched_stop = false;
    bool sched_poisoned = false;
    bool sched_active = false;
    std::thread sched_thread;
    // Opt-in DS4.1 multi-slot scheduler (active only when VJ_DS41_MULTI_SLOT=1 && max_batch_slots > 1).
    std::unique_ptr<ds41slots::Ds41SlotScheduler> ds41_slot_sched;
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

// The dual raw plan as the engine would lower it, against its exact shape guard; no device. True without VJ_DS41_DUAL_PLAN_RAW=1.
bool ds41_dual_raw_dry_run(const std::string& artifact, uint32_t tp, std::string* text);

class VmEngine : public universal::Engine {
public:
    // Builds every replica; false (and *why) on any setup failure, with nothing half-initialised in use.
    static std::unique_ptr<VmEngine> create(const universal::Executor& ex, std::shared_ptr<Backend> be, Options opt,
                                            std::string* why);
    serve::GenerateResult generate(const serve::GenerateRequest& req, const serve::TokenSink& sink) override;
    // --dump-logits: finalize the VJLG v1 header/count and close the dump file (idempotent).
    bool flush_logits_dump(std::string* why = nullptr);
    std::string name() const override { return "universal-vm/" + be_->name(); }
    const vmplan::TokenPlan& plan() const { return plan_; }
    const vmplan::TokenPlan* raw_plan() const { return raw_plan_.get(); }
    const spec::SpecPlan& spec_plan() const { return spec_plan_; }
    const std::vector<std::unique_ptr<Replica>>& replicas() const { return reps_; }
    uint32_t ops_per_token() const { return ops_; }
    const EngramHost& engram() const { return eng_; }
    uint64_t sequence_resets() const { return resets_.load(); }
    uint32_t active_sessions() const { return active_sessions_.load(); }
    // Layouts the descriptors cannot express yet (named, never silently bound): reported in the scorecard.
    const std::vector<std::string>& gaps() const { return gaps_; }
    ~VmEngine() override;

    friend struct Ds41FastVerifyTest;
    friend struct Ds41VerifyBatchBoundaryTest;
    friend struct Ds41VerifyDenseV2Test;
    friend struct Ds41VerifyArPostSplitTest;
    friend struct Ds41VerifyDownV3Test;
    friend struct Ds41VerifyBatchAttnTest;
    friend struct Ds41VerifyPacketsTest;
    friend struct Ds41DualPlanTest;
    friend struct Ds41HeadRescanTest;
    friend struct Ds41PrefillSafetyTest;  // offline CPU hook for tests/test_ds41_prefill_safety.cpp (no API surface)

private:
    VmEngine() = default;
    // Offline CPU hook: resolve one WoA W4 verify step through the shared verify layout.
    bool ds41_woa_w4_verify_probe(const RankState& s, size_t sa, uint32_t M, std::vector<uint8_t>* first_args) const;
    bool setup_replica(const universal::Executor& ex, Replica& r, std::string* why);
    static std::unique_ptr<VmEngine> create_impl(const universal::Executor& ex, std::shared_ptr<Backend> be,
                                                Options opt, bool sizing_only, std::string* why);
    bool setup_dual_raw(const universal::Executor& ex, std::string* why);
    bool prepare_raw_seed(Replica& raw, std::string* why);
    bool submit_raw_seed(Replica& raw, uint32_t pos, std::string* why);
    bool raw_step(Replica& owner, int32_t tok, uint32_t pos, int32_t* next, std::string* why,
                  bool need_logits, bool check_io, bool seed);
    bool setup_engram(const universal::Executor& ex, std::string* why);
    bool setup_ds41_engram(std::string* why);
    bool ds41_engram_step(StepUploads& uploads, Replica& r, std::string* why);
    bool engram_step(StepUploads& uploads, Replica& r, int32_t tok, uint32_t pos, std::string* why);
    bool setup_ple(const universal::Executor& ex, std::string* why);
    bool ple_step(Replica& r, uint32_t pos, std::string* why);
    // Rewrites every position-following by-value kernarg word (RankState::pos_patches) for token position `pos`.
    bool prepare_dspark_proposal(Replica& r, std::string* why);
    bool prepare_dspark_loop(Replica& r, std::string* why);
    bool dspark_loop_logp(const Replica& r, double* logp, std::string* why);
    bool seed_dspark_loop(Replica& r, uint32_t pos, uint32_t prefix, std::string* why);
    void patch_positions(Replica& r, uint32_t pos, bool proposal_only = false);
    bool has_pos_patches(const Replica& r) const;
    bool patch_rows_or_refuse(Replica& r, uint32_t pos0, uint32_t M, const char* who, std::string* why);
    bool step(Replica& r, int32_t tok, uint32_t pos, int32_t* next, std::string* why, bool need_logits = true,
              bool check_io = true);
    bool run_token_program(Replica& r, int32_t tok, uint32_t pos, int32_t* next, std::string* why,
                           bool need_logits, bool check_io, bool draft_only, uint32_t dspark_prefix = 0,
                           const Backend::DownloadRequest* proposal_readback = nullptr, bool seed_raw = false,
                           kfd::KapatchChain* chain = nullptr);
    bool snapshot_recurrent(Replica& r, std::vector<std::vector<std::vector<uint8_t>>>* snap, std::string* why);
    bool restore_recurrent(Replica& r, const std::vector<std::vector<std::vector<uint8_t>>>& snap, std::string* why);
    bool restore_recurrent_slot(Replica& r, uint32_t slot, std::string* why, bool skip_gdn_state = false);
    bool commit_eq3_gdn(Replica& r, uint32_t M, uint32_t commit_a, std::string* why);
    struct SampledRequest;
    bool step_batch(Replica& r, int32_t root_tok, const std::vector<int32_t>& draft, uint32_t pos0,
                    std::vector<int32_t>* accepted_out, int32_t* bonus_out, std::string* why,
                    ds41::driftguard::Request* drift = nullptr, const float* draft_probs = nullptr,
                    uint32_t n_draft_probs = 0u, bool verify_m1_k0 = false, SampledRequest* sampled = nullptr,
                    uint32_t moe_live_rows = 0u, kfd::KapatchChain* chain = nullptr);
    // VJ_DS41_DEPTH_GOV=1 k=0 cycle on a DS41 verify plan: the committed token is row 0 of an M=2 batched verify whose
    // single draft is a free guess (the probe's top-1, a suffix continuation, or the root), so k=0 uses the exact
    // verify kernels of every k>0 cycle and never the plan's scalar TargetSeed program, whose numerics differ.
    // VJ_DS41_DEPTH_GOV_RAW_STEP=1 restores the scalar step() (faster, not bit-exact with DEPTH_GOV=0).
    bool depth_gov_verify_row_ok(const Replica& r, uint32_t pos) const;
    bool depth_gov_zero_step(Replica& r, int32_t root, int32_t guess, uint32_t pos, std::vector<int32_t>* accepted_out,
                             int32_t* bonus_out, std::string* why, ds41::driftguard::Request* drift = nullptr);
    bool step_tree(Replica& r, const spec::VerifyTree& tree, uint32_t tree_kind, uint32_t pos0,
                   std::vector<int32_t>* accepted_out, int32_t* bonus_out,
                   std::vector<uint32_t>* path_rows_out, std::string* why);
    bool verify_batch(Replica& r, const int32_t* toks, uint32_t pos0, uint32_t M, int32_t* preds_out,
                      bool save_verify_snaps, std::string* why, uint32_t tree_kind = 0u);
    void prewarm_ds41_verify(Replica& r);
    // True M-token batched prefill chunk over vj_vm_gemm.hsaco + vj_vm_batch_ops.hsaco (1 doorbell/chunk).
    enum class StepAdmission { Refused, Quiesced, Admitted };
    bool prefill_chunk(Replica& r, const int32_t* toks, uint32_t pos0, uint32_t M, std::string* why,
                       int32_t* preds_out = nullptr, bool save_verify_snaps = false,
                       bool use_eq3_verify = false, uint32_t slot_id = 0u, Ds41VerifyPass* ds41_pass = nullptr,
                       uint32_t ced_layers = 40u, bool prompt_seed = false, uint32_t next_seed_rows = 0u,
                       bool slot_prefill = false, ds41slots::DecodeBatchPlan* decode = nullptr,
                       StepAdmission* admission = nullptr, uint32_t next_seed_rows2 = 0u);
    // VJ_DS41_FAST_PREFILL=1 DS41 chunked batched prefill: M = 2..batch_M prompt tokens over the batched DS41
    // arena, replacing the dense Q8 GEMMs (vj_prefill_gemm_q8), wo_a (olora_wo_a_fp8_kernel<8>) and grouped MoE
    // (vj_prefill_moe_q3_grouped); the remaining standalone glue runs its M-token form where one exists, else
    // per token on token m's batch-arena slot. Never called with the lever off.
    w23::Ahead ahead_;  // one prompt at a time (owner.mu)
    bool prefill_chunk_ds41(Replica& r, const int32_t* toks, uint32_t pos0, uint32_t M, std::string* why,
                            int32_t* preds_out, bool save_verify_snaps, bool use_eq3_verify, uint32_t slot_id,
                            uint32_t ced_layers = 40u);
    // Multi-sequence weight-once decode step (B = 1..12 independent sequences on one replica, 1 doorbell).
    bool step_decode_batch(Replica& r, const uint32_t* slot_ids, const uint32_t* slot_pos, const int32_t* toks,
                           uint32_t B, int32_t* preds_out, std::string* why);
    bool reset_slot(Replica& r, uint32_t slot_id, std::string* why);
    // draft_out[0] receives the prediction for the last row (toks[M-1]). p_out, when non-null, receives the
    // draft head's pairwise top-1 probability (sigmoid(top1 - top2)) or -1 when the head did not report it.
    bool mtp_run(Replica& r, const int32_t* toks, uint64_t hid_va, uint32_t pos0, uint32_t M, int32_t* draft_out,
                 std::string* why, int32_t* draft_out2 = nullptr, float* p_out = nullptr);
    bool diag_hidden_row(Replica& r, const std::string& out, uint32_t pos, uint32_t m, uint32_t row, bool verify, int32_t tok, int32_t pred, std::string* why);
    bool diag_teacher_forced(Replica& r, const char* spec, int32_t last, uint32_t pos, int32_t* next, std::string* why);
    bool prefill_batch(Replica& r, const std::vector<int32_t>& prompt, uint32_t* pos, int32_t* next,
                       std::string* why, bool spec_off = false, uint32_t* reused_tokens = nullptr,
                       const std::function<bool()>& cancelled = {}, bool allow_verify_m1 = false,
                       uint64_t exact_fingerprint = 0);
    // Prompt prefill hook: rebuild the dynamic 32K DSpark shortlist and upload ONLY the swapped rows.
    bool apply_dspark_dynamic_shortlist(Replica& r, uint32_t pos, const std::vector<int32_t>& context, std::string* why);
    // iHC MLA hybrid batch helpers (VJ_HY4_BATCH_PREFILL / VJ_HY4_BATCH_VERIFY).
    bool hy4_fb_classify(RankState& s, const std::vector<std::pair<uint32_t, uint32_t>>& range, uint32_t op_end,
                         std::string* why) const;
    bool hy4_fb_copy(const RankState& s, uint32_t i, uint32_t m, uint32_t pos, vm::VjVmOpDesc* out,
                     std::vector<uint8_t>* side, std::string* why, uint32_t sid = UINT32_MAX) const;
    // Hy4 M = 2..8 fast batch (VJ_HY4_FAST_BATCH=1): the plan is built once per rank at setup, and one chunk's
    // dispatches carry only M and pos0 in their 24 B of kernargs.
    bool hy4_fast_setup(RankState& s, uint32_t rank, std::string* why);
    // Large-M prefill suite: resolve the code objects' kernels and size the descriptor arena (rank-local, before any
    // token runs).
    bool fast_prefill_setup(RankState& s, uint32_t rank, std::string* why);
    uint64_t fast_kernel(const RankState& s, const char* symbol) const;
    // Stage one descriptor into the chunk image and append its dispatch. grid_x = workgroups * wg_x and
    // kernarg_bytes = 24 are taken from the suite's Launch, so no call site can get either wrong.
    bool fast_push(RankState& s, std::vector<uint8_t>* stage, std::vector<BatchDispatch>* ds, const void* desc,
                   size_t desc_bytes, const fpsuite::Launch& l, bool barrier, std::string* why) const;
    BatchDispatch hy4_fast_dispatch(const RankState& s, const hy4f::Step& st, uint32_t M, uint32_t pos0) const;
    bool engram_rows_host(const int32_t* hist, size_t n_hist, int32_t tok, uint32_t pos, float* rows_all,
                          float* valid_all, std::string* why);
    void batch_worker_loop(Replica& r, void (*before_admit)(bool decode) = nullptr);
    serve::GenerateResult generate_impl(const serve::GenerateRequest& req, const serve::TokenSink& sink,
                                        sampling::CommittedLoopGuard& guard);
    size_t committed_rows(Replica& r, const int32_t* ids, size_t n) const;
    serve::GenerateResult generate_batched(Replica& r, const serve::GenerateRequest& req, const serve::TokenSink& sink);
    std::shared_ptr<Backend> be_;
    uint32_t context_capacity() const;
    uint32_t generation_limit(uint32_t requested) const;
    Options opt_;
    vmplan::TokenPlan plan_;
    std::unique_ptr<const vmplan::TokenPlan> raw_plan_;
    std::unique_ptr<vmaudit::Report> audit_;
    spec::SpecPlan spec_plan_;
    EngramHost eng_;
    std::unique_ptr<vmds41::EngramHost> ds41_en_;  // DS41 Engram host reader (null: the plan has no Ds41Engram launch)
    // VJ_DS41_ENGRAM_DEEP_PREFETCH=1: double-buffered pinned SDMA pump for Engram layer rows
    // (overlaps PCIe H2D with the already-submitted GPU prefix; lazily created, KFD only).
    std::unique_ptr<vmengine::EngramDmaPump> engram_dma_;
    PleHost ple_;
    // VJ_DS41_TAG_MRI=1: rank-0 16 KiB stamp buffer and the vj_kfd_stamp_realtime kernel object (0 = off).
    uint64_t tag_mri_va_ = 0;
    uint64_t tag_mri_ko_ = 0;
    uint32_t tag_mri_rank_ = UINT32_MAX;
    uint32_t tag_mri_cap_ = 0;
    struct DraftStamp { uint32_t rank; uint64_t va, ko; };
    std::vector<DraftStamp> dspark_stamps_;  // first replica only, in submission order
    uint32_t plan_hc_ = 0;  // hyper-connection streams ($hc = plan_hc_ copies of the embedding)
    // VEGAJET_EQ3_GDN=1: allocate the Eq3 GDN tree scratch and allow the tree verify launch. Unset or 0 leaves
    // every tree allocation, upload and dispatch out of the binary's runtime path (today's behaviour).
    bool eq3_gdn_ = false;
    std::atomic<uint64_t> resets_{0};
    std::atomic<uint32_t> active_sessions_{0};
    std::vector<std::string> gaps_;
    std::unique_ptr<WeightStreamer> emb_;  // token_embd rows gathered on the host per token (step 2 embedding)
    // --dump-hidden capture state. hidden_path_ is set at create; hidden_ exists only during a generate() call.
    std::string hidden_path_;
    std::unique_ptr<dumphidden::Sink> hidden_;
    std::map<int, std::vector<float>> hidden_prefill_;                 // real layer id -> last prefill token hidden
    std::map<int, std::map<int, std::vector<float>>> hidden_decode_;   // decode step -> layer id -> hidden
    std::vector<int32_t> hidden_tokens_;
    int hidden_prompt_len_ = 0;
    uint32_t hidden_dim_ = 0, hidden_hc_ = 1;
    void flush_hidden();
    // --dump-logits VJLG v1 capture state (logits_dump_ is opened lazily on the first captured prompt row).
    std::string logits_dump_path_;
    std::unique_ptr<logitsdump::VjlgWriter> logits_dump_;
    bool read_logits_row(Replica& r, std::vector<float>& row, std::string* why);
    bool capture_logits_row(Replica& r, std::string* why);
    // DFly2-B6 block drafter (VJ_DFLY2=<dir>, core/dfly2_drafter.hpp): replica 0, rank 0. nullptr = off.
    std::unique_ptr<dfly2::HostModel> dfly2_model_;
    std::unique_ptr<dfly2::GpuDrafter> dfly2_;
    void* dfly2_head_map_ = nullptr;
    size_t dfly2_head_map_len_ = 0;
    bool setup_dfly2(std::string* why);
    int emb_fd_ = -1;
    void* emb_map_ = nullptr;       // read-only view of the token_embd rows (page-aligned start), nullptr = pread
    size_t emb_map_len_ = 0;
    const uint8_t* emb_rows_ptr_ = nullptr;  // row 0 inside emb_map_
    uint64_t emb_off_ = 0;
    uint64_t emb_cols_ = 0;
    ds41slots::TokenizerGate tokenizer_gate_;
    uint64_t emb_rows_ = 0;
    uint64_t kapatch_table_va_ = 0;
    uint64_t emb_rb_ = 0;
    uint32_t emb_type_ = 0;
    bool reset_sequence(Replica& r, std::string* why);
    bool seed_constants(Replica& r, std::string* why);  // value-arena constants, after every arena zeroing
    // Single-copy DS4.1 prefix KV cache (core/prefix_cache_12g): host RAM capped <= 12 GiB, 128-token chunks,
    // LRU eviction + optional NVMe spill. Hooks live only in prompt prefill (prefill_batch); decode step() is
    // untouched. A hit restores the replicas' cmp/ikey/pool + 128-token win ring on every rank and prefills only
    // the uncached suffix (or the SWA replay tail from the deepest stored window anchor).
    bool prefix_cache_setup(std::string* why);
    bool prefix_cache_restore_prompt(Replica& r, const std::vector<int32_t>& prompt, uint32_t lookup_tokens,
                                     bool dspark, prefix12g::RestorePlan& plan, std::string* why,
                                     uint64_t exact_fingerprint = 0);
    bool prefix_cache_save_boundary(Replica& r, const std::vector<int32_t>& prompt, uint32_t boundary,
                                    prefix12g::SaveCursor& cursor, bool sparse, bool capture_window,
                                    prefix12g::ExactPrediction exact = {});
    // Decode-side capture (multi-turn hits): KV of seq[0, pos) is committed on every rank. Fills the missing chunks
    // of the chain and stores a (possibly late) anchor at a stride crossing or terminal commit.
    bool prefix_cache_save_committed(Replica& r, const std::vector<int32_t>& seq, uint32_t pos, bool answer_end,
                                     prefix12g::SaveCursor& cursor);
    prefix12g::StateIO prefix_cache_io(Replica& r);
    void prefix_cache_disable(const std::string& why);  // fail closed (single-copy guard refused a capture)
    void dump_prefill_state(Replica& r, uint32_t pos);
    void prefix_cache_trace(Replica& r, const char* what, uint32_t pos);  // VJ_PREFIX_CACHE_TRACE=1 per-rank region digests
    uint32_t prefix_cache_anchor_flags(const Replica& r, uint32_t pos) const;
    // Joint host-RAM budget of the prefix KV cache and the Engram row LRU (core/host_cache_budget.hpp), probed once.
    const hostcache::Budget& host_cache_budget();
    hostcache::Budget host_budget_{};
    bool host_budget_ready_ = false;
    std::unique_ptr<prefix12g::PrefixCache> prefix_cache_;
    prefix12g::RestoreRequirements prefix_requirements_;
    bool prefix_cache_on_ = false;
    bool prefix_cache_decode_ = false;  // VEGAJET_PREFIX_CACHE_DECODE=1 enables decode-side capture (opt-in)
    uint64_t prefix_cache_hit_requests_ = 0, prefix_cache_hit_tokens_ = 0, prefix_cache_restore_ms_ = 0;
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
    // Sizing-only: reserve a two-sided sign plane in addition to the W7 FITQ images.
    bool ds41_fitq_sign_plane = false;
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
std::shared_ptr<Backend> open_kfd_backend(uint32_t ranks, const std::string& hsaco_dir, std::string* why,
                                          const vmplan::TokenPlan* plan = nullptr);

// The engine factory for universal::ExecutorOptions::engine_factory. With `backend` empty it opens the KFD
// backend (and so fails cleanly in ctest / without VJ_ALLOW_GPU=1).
universal::EngineFactory make_factory(Options opt, std::shared_ptr<Backend> backend = {}, std::string hsaco_dir = {});

}  // namespace vegajet::vmengine
