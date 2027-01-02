// SPDX-License-Identifier: AGPL-3.0-only
// Real setup_replica + token submission with synthetic metadata. No checkpoint or GPU.
#include "core/dspark_shortlist.hpp"
#include "core/spec_cascade.hpp"
#include "core/vm_dspark_straight.hpp"
#include "core/ds41_dspark_dloop.hpp"
#include "core/vm_lower_ds41.hpp"
#include "core/vm_engine.hpp"
#include "core/quiesce.hpp"
#include "core/committed_loop_guard.hpp"
#include "core/vm_dataflow.hpp"
#include "core/universal_executor.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_dspark_straight_abi.hpp"
#include "ops/kernels/vj_dspark_woa.hpp"
#include "ops/kernels/vj_dspark_ultra_v2.hpp"
#include "ops/kernels/vj_dspark_ultra_v3.hpp"
#include "ops/kernels/vj_dspark_v4.hpp"
#include "ops/kernels/vj_dspark_attention_abi.hpp"
#include "ops/kernels/vj_ds41_verify_tree.hpp"
#include "core/ds41_verify_tree.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <unistd.h>

using namespace vegajet;
using namespace vegajet::vmplan;
namespace ve = vegajet::vmengine;
#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr,"line %d %s: %s\n", __LINE__, #c, why.c_str()); return 1; } } while (0)

namespace vegajet::vmengine {
using Epoch = std::array<uint32_t, 4>;  // BAR0 stream, epoch, tile count, SYSTEM fence
struct ProposalEvidence {
    std::vector<std::vector<Epoch>> epochs;
    std::array<int32_t, 5> ids{};
    std::array<float, 5> confidence{};
};
// Model only the head outputs. Inspect the real bound launches and the actual
// staged proposal anchor, not a reconstruction of generation's token logic.
struct DsparkMock : MockBackend {
    using MockBackend::MockBackend;
    bool active = false;
    Replica* replica = nullptr;
    const TokenPlan* plan = nullptr;
    int32_t scalar_pred = 5103;
    std::vector<int32_t> anchors;
    ProposalEvidence evidence;
    unsigned prompt = 0, target = 0, combined_reads = 0, batched_proposal_reads = 0;
    unsigned mri_samples = 0, verify_reads = 0, prep_ranks = 0;
    int reject = -1;
    uint32_t verify_pos = 0;
    bool loop_test = false, high_conf = true;
    std::vector<float> conf_logits;  // synthetic per-slot DSpark confidence logits (empty => zeros => p=0.5)
    uint64_t stamp_va = 0;
    std::vector<uint32_t> proposal_pos;
    std::map<uint64_t, uint32_t> simulated_kv[3];
    // W88 tree-verify oracle: a fixed target stream truth(p); a verify row predicts truth(pos + 1) only when every
    // token on its ancestor chain is the true token at that position. DSpark proposals cycle through six
    // acceptance shapes so both linear and tree verify see full / partial / branch-B / zero acceptance.
    bool oracle = false, adaptive = false, rescue = false;
    uint64_t pass_anc = 0;
    uint32_t pass_rows = 0, wide_passes = 0, rescued_second = 0;
    std::array<int32_t, 12> pass_tokens{};
    uint32_t oracle_n = 0, cur_pos0 = 0;
    bool linear_truth = false;
    int32_t cur_anchor = -1;
    std::array<int32_t, 3> cur_a{};
    std::array<int32_t, 2> cur_b{};
    unsigned tree_passes = 0, linear_passes = 0, commit_dispatches = 0, tree_rope = 0, tree_csa = 0, tree_idx = 0;
    unsigned undo_copies = 0, linear_copies = 0, short_rows = 0;  // undo_copies: ring save/undo copies inside tree passes  // short_rows: M <= 3 (fewer than 3 drafts: never a tree)
    bool pass_tree = false;  // a tree attention dispatch was submitted since the last proposal
    std::vector<std::string> oracle_errors;
    // A repeated phrase gives the adaptive run real suffix hits after a cold start.
    static int32_t truth(uint32_t p) { return int32_t(3000u + ((p % 31u) * 37u) % 997u); }
    void propose_oracle(uint32_t pos0, int32_t anchor) {
        pass_tree = false;
        pass_anc = pass_rows = 0;
        cur_pos0 = pos0;
        cur_anchor = anchor;
        const auto T = [&](uint32_t k) { return truth(pos0 + k); };
        switch (oracle_n++ % 6u) {
        case 0: cur_a = {T(1), T(2), T(3)}; cur_b = {T(1) + 1, T(2) + 1}; break;          // A depth 3
        case 1: cur_a = {T(1) + 5, T(2), T(3)}; cur_b = {T(1), T(2)}; break;               // B depth 2
        case 2: cur_a = {T(1) + 5, T(2), T(3)}; cur_b = {T(1), T(2) + 5}; break;           // B depth 1
        case 3: cur_a = {T(1), T(2) + 5, T(3)}; cur_b = {T(1) + 3, T(2)}; break;           // A depth 1
        case 4: cur_a = {T(1) + 5, T(2), T(3)}; cur_b = {T(1) + 6, T(2)}; break;           // reject at the root
        default: cur_a = {T(1), T(2), T(3) + 5}; cur_b = {T(1) + 2, T(2)}; break;          // A depth 2
        }
    }
    bool computes() const override { return active; }
    bool supports_batch_dispatch() const override { return active; }
    unsigned token_groups = 0, drained = 0;
    bool interrupt_prefill = false;
    bool wait(uint32_t rank, std::string* why) override {
        if (vj_quiesce_requested()) drained |= 1u << rank;
        return MockBackend::wait(rank, why);
    }
    bool submit_tokens(const TokenSubmission* subs, size_t n, size_t bytes, std::string* why) override {
        ++token_groups;
        if (interrupt_prefill) std::raise(SIGUSR1);
        if (!replica) return Backend::submit_tokens(subs, n, bytes, why);
        if (n != 3) return (*why = "expected TP=3 submission", false);
        std::vector<size_t> rank0_schedule;
        const bool extension = loop_test && !replica->st[0].dspark_loop.layers.empty() &&
                               subs[0].launches != &replica->st[0].dspark_replay.launches &&
                               subs[0].count == replica->st[0].dspark_replay.launches.size();
        if (subs[0].tag_mri) {
            if (++mri_samples != 1 || anchors.size() != 1 || subs[0].count != 68 ||
                subs[1].tag_mri || subs[2].tag_mri || subs[0].stamp_va != stamp_va || !subs[0].stamp_kernel_object)
                return (*why = "incorrect DSpark MRI arming", false);
            std::vector<uint64_t> stamps(subs[0].count + 1);
            for (size_t j = 0; j < stamps.size(); ++j) stamps[j] = 100000 + 250 * j;
            if (!upload(0, stamp_va, stamps.data(), stamps.size() * sizeof(uint64_t), why)) return false;
        }
        for (size_t t = 0; t < n; ++t) {
            auto& st = replica->st[t];
            std::vector<size_t> schedule;
            std::vector<Epoch> epochs;
            uint64_t block_va = 0;
            int32_t block_layer = -1;
            size_t li = 0, drafts = 0, seeds = 0, heads = 0;
            for (const auto& bound : *subs[t].launches) {
                while (li < st.launches.size() && st.launches[li].kernarg != bound.kernarg) ++li;
                if (li == st.launches.size()) return (*why = "unknown filtered launch", false);
                const size_t pi = st.launch_plan_li.empty() ? li : st.launch_plan_li.at(li);
                const auto& l = plan->launches.at(pi);
                schedule.push_back(pi);
                if (l.tag == "mtp_block_store_batch") {
                    vjdsparkattn::BlockStoreArgs a{};
                    if (!bound.direct_kernarg || bound.direct_bytes != sizeof a || bound.system_collective)
                        return (*why = "invalid fused block-store packet", false);
                    std::memcpy(&a, bound.direct_kernarg, sizeof a);
                    if (!a.block || a.pos + 1u != replica->dspark_window.end + (extension ? 3u : 0u))
                        return (*why = "fused block-store position was not patched", false);
                    block_va = a.block;
                    block_layer = l.layer;
                } else if (l.attrs.count("dspark_qb_store")) {
                    vjdsparkv3::QbStoreV3Args a{};
                    if (!bound.direct_kernarg || bound.direct_bytes != sizeof a || bound.system_collective)
                        return (*why = "invalid fused qb-store packet", false);
                    std::memcpy(&a, bound.direct_kernarg, sizeof a);
                    if (!a.s.block || a.s.pos + 1u != replica->dspark_window.end + (extension ? 3u : 0u))
                        return (*why = "fused qb-store position was not patched", false);
                    block_va = a.s.block;
                    block_layer = l.layer;
                } else if (l.tag == "mtp_attention_batch") {
                    uint64_t awin = 0, ablk = 0; uint32_t apos = 0;
                    if (!bound.direct_kernarg || bound.system_collective ||
                        (bound.direct_bytes != sizeof(vjdsparkattn::BatchArgs) &&
                         bound.direct_bytes != sizeof(vjdsparkv3::AttentionBatchV3Args)))
                        return (*why = "invalid batched attention packet", false);
                    if (bound.direct_bytes == sizeof(vjdsparkv3::AttentionBatchV3Args)) {
                        vjdsparkv3::AttentionBatchV3Args a{};
                        std::memcpy(&a, bound.direct_kernarg, sizeof a);
                        awin = a.window; ablk = a.block; apos = a.pos;
                    } else {
                        vjdsparkattn::BatchArgs a{};
                        std::memcpy(&a, bound.direct_kernarg, sizeof a);
                        awin = a.window; ablk = a.block; apos = a.pos;
                    }
                    if (!block_va || ablk != block_va || l.layer != block_layer ||
                        apos + 1u != replica->dspark_window.end + (extension ? 3u : 0u))
                        return (*why = "batched attention used the wrong block or position", false);
                    if (extension && std::none_of(st.dspark_loop.layers.begin(), st.dspark_loop.layers.end(),
                            [&](const auto& layer) { return layer.scratch == awin; }))
                        return (*why = "extension did not read its scratch window", false);
                }
                if (l.attrs.count("draft_only") && bound.bar0_collective) {
                    uint32_t epoch = 0;
                    if (!bound.direct_kernarg || bound.bar0_epoch_off + 4ull > bound.direct_bytes || !bound.system_collective)
                        return (*why = "proposal lost a collective's by-value epoch or SYSTEM fence", false);
                    std::memcpy(&epoch, bound.direct_kernarg + bound.bar0_epoch_off, 4);
                    if (!epoch) return (*why = "zero proposal BAR0 epoch", false);
                    epochs.push_back({bound.bar0_epoch_stream, epoch, bound.bar0_tiles, bound.system_collective});
                }
                drafts += l.attrs.count("draft_only");
                seeds += l.attrs.count("verify_seed");
                heads += l.layer < 0;
                ++li;
            }
            if (drafts) {
                if (drafts != subs[t].count || seeds || heads) return (*why = "proposal replays target/seed", false);
                if (!t) {
                    rank0_schedule = schedule;
                    evidence.epochs.push_back(epochs);
                } else if (schedule != rank0_schedule || epochs != evidence.epochs.back()) {
                    return (*why = "TP proposal ranks disagree on schedule or BAR0 epochs", false);
                }
                int32_t anchor = -1;
                if (!download(t, &anchor, st.dspark_did0_va, 4, why)) return false;
                if (t == 0) {
                    anchors.push_back(anchor);
                    proposal_pos.push_back(replica->dspark_window.end - 1 + (extension ? 3u : 0u));
                }
                else if (anchors.back() != anchor) return (*why = "inconsistent staged TP anchor", false);
                if (oracle) {
                    if (t == 0) propose_oracle(replica->dspark_window.end, anchor);
                    const size_t slots = st.dspark_ids.size();
                    std::vector<uint32_t> res(1 + 2 * slots + 2);
                    res[0] = static_cast<uint32_t>(anchor);
                    for (size_t j = 0; j < slots; ++j) {
                        res[1 + j] = uint32_t(j < 3 ? cur_a[j] : truth(cur_pos0 + 1 + uint32_t(j)));
                        // Mix strong linear chains with weak singletons (including
                        // both runner-up hits and total misses) on the same plan.
                        const float c = rescue ? (oracle_n % 6 == 1 ? 4.f : j ? -2.f : .2f)
                                               : adaptive ? .2f : 4.f;
                        std::memcpy(&res[1 + slots + j], &c, 4);
                    }
                    res[1 + 2 * slots] = uint32_t(cur_b[0]);
                    res[2 + 2 * slots] = uint32_t(cur_b[1]);
                    // Without the tree slot the arena word after the confidences belongs to another value.
                    const bool tree_slot = st.dspark_tree_b_va == st.dspark_readback_va + 4ull * (1 + 2 * slots);
                    if (!upload(t, st.dspark_readback_va, res.data(), (tree_slot ? res.size() : res.size() - 2) * 4, why))
                        return false;
                    continue;
                }
                std::vector<uint32_t> result(1 + 2 * st.dspark_ids.size());
                result[0] = static_cast<uint32_t>(anchor);
                for (size_t j = 0; j < st.dspark_ids.size(); ++j)
                    result[1 + j] = static_cast<uint32_t>(anchor + int32_t(j) + 1);
                for (size_t j = 0; j < st.dspark_ids.size(); ++j) {
                    const float c = j < conf_logits.size() ? conf_logits[j] : 0.0f;
                    std::memcpy(&result[1 + st.dspark_ids.size() + j], &c, sizeof(float));
                }
                if (!upload(t, st.dspark_readback_va, result.data(), result.size() * 4, why)) return false;
                if ((!extension && subs[t].launches != &st.dspark_replay.launches) || subs[t].kernargs != &st.dspark_replay.args)
                    return (*why = "proposal did not use cached submission storage", false);
                auto& replay = st.dspark_replay;
                for (size_t j = 0; j < replay.indices.size(); ++j) {
                    const size_t li = replay.indices[j];
                    const auto& base = st.launches[li];
                    const auto& cached = replay.launches[j];
                    std::array<uint8_t, kKernargBytes> rebuilt{};
                    std::memcpy(rebuilt.data(), st.kernarg_host.data() + li * kKernargBytes, rebuilt.size());
                    if (!base.direct_kernarg) {
                        uint32_t cp = 0;
                        std::memcpy(&cp, rebuilt.data() + 12, 4);
                        cp = (cp & ~3u) | st.dspark_bar_sense;
                        std::memcpy(rebuilt.data() + 12, &cp, 4);
                    }
                    if (std::memcmp(rebuilt.data(), replay.args.data() + j * kKernargBytes, rebuilt.size()) ||
                        base.kernel_object != cached.kernel_object || base.grid_x != cached.grid_x ||
                        base.direct_bytes != cached.direct_bytes || base.direct_kernarg != cached.direct_kernarg ||
                        (base.direct_bytes && std::memcmp(base.direct_kernarg, cached.direct_kernarg, base.direct_bytes)))
                        return (*why = "cached proposal differs from rebuilt descriptor", false);
                }
            } else {
                if (!seeds) return (*why = "target launch missing seeds", false);
                if (t == 0) ++(heads ? target : prompt);
                if (heads) {
                    IoBlock io{};
                    io.next = scalar_pred;
                    if (t == n - 1) ++scalar_pred;
                    if (!upload(t, st.io, &io, sizeof io, why)) return false;
                }
            }
        }
        return true;
    }
    bool submit_batch_dispatches(uint32_t rank, const std::vector<BatchDispatch>& batch, std::string* why) override {
        if (oracle && replica) {
            const auto& st = replica->st[rank];
            const auto& tr = st.ds41_tree;
            uint64_t ring = 0;
            for (const auto& sd : st.standalone)
                if (sd.symbol == "vj_ds41_ring_fuse") { ring = sd.kernel_object; break; }
            for (const auto& d : batch) {
                if (d.kernel_object == st.batch_k.memcpy_u32 && d.kernarg_bytes == 24) ++(pass_tree ? undo_copies : linear_copies);
                if (!tr.ready || !d.kernel_object) continue;
                if (d.kernel_object == tr.k_commit) {
                    vjds41tree::CommitArgs a{};
                    std::memcpy(&a, d.kernarg, sizeof a);
                    if (a.entries != tr.commit_table_va || a.n_entries != tr.commits.size() || a.pos0 != cur_pos0 ||
                        !a.accepted || a.accepted >= pass_rows)
                        oracle_errors.push_back("bad commit args");
                    // The winning path must be the oracle's: every committed row carries the true token.
                    for (uint32_t e = 1; e <= a.accepted; ++e) {
                        const uint32_t row = vjds41tree::path_row(a.path, e);
                        if (row >= pass_rows || pass_tokens[row] != truth(cur_pos0 + e)) oracle_errors.push_back("commit path is not the true path");
                        if (!rank && adaptive && e == 2 && row == 4 && cur_a[1] != truth(cur_pos0 + e)) ++rescued_second;
                    }
                    if (!rank) ++commit_dispatches;
                } else if (d.kernel_object == tr.k_rope || d.kernel_object == tr.k_csa || d.kernel_object == tr.k_reduce) {
                    uint64_t anc;
                    uint32_t pos;
                    if (d.kernel_object == tr.k_rope) {
                        vjds41tree::RopeRingTreeArgs a{};
                        std::memcpy(&a, d.kernarg, sizeof a);
                        anc = a.anc;
                        pos = a.rope.ring.start_pos;
                    } else {
                        vjds41tree::CsaTreeArgs a{};
                        std::memcpy(&a, d.kernarg, sizeof a);
                        anc = a.anc;
                        pos = a.split.attn.csa.pos;
                    }
                    if ((!adaptive && anc != 0x2b150b050301ull) || !anc || pos != cur_pos0 ||
                        (pass_anc && anc != pass_anc) || d.grid_z > 12 || (pass_rows && pass_rows != d.grid_z))
                        oracle_errors.push_back("stale tree attention args");
                    pass_anc = anc;
                    pass_rows = d.grid_z;
                    if (!rank && d.kernel_object != tr.k_reduce) ++(d.kernel_object == tr.k_rope ? tree_rope : tree_csa);
                    pass_tree = true;
                } else if (d.kernel_object == tr.k_pool || d.kernel_object == tr.k_fp4 || d.kernel_object == tr.k_score ||
                           d.kernel_object == tr.k_select) {
                    vjidx::TreeIdxArgs a{};
                    std::memcpy(&a, d.kernarg, sizeof a);
                    if ((pass_anc && a.anc != pass_anc) || a.rows.pos0 != cur_pos0) oracle_errors.push_back("stale tree index args");
                    pass_anc = a.anc;
                    if (!rank) ++tree_idx;
                } else if (pass_tree && d.kernel_object == ring) {
                    // Scalar seed-ring replay: the kernel adds its own slot offset. Check the effective
                    // destination, not just the patched position, even across the 128-slot wrap.
                    uint64_t base;
                    uint32_t pos;
                    std::memcpy(&base, d.kernarg + 8, 8);
                    std::memcpy(&pos, d.kernarg + 24, 4);
                    bool ok = false;
                    for (const auto& c : tr.commits) {
                        if (c.kind || c.n != 128 || c.row_bytes != 528) continue;
                        if (pos == cur_pos0 && base == c.live) ok = true;
                        for (unsigned m = 1; m < pass_rows; ++m)
                            if (pos == cur_pos0 + vjds41tree::depth(pass_anc, m) &&
                                base + (pos % c.n) * c.row_bytes == c.tree + m * c.tree_stride) ok = true;
                    }
                    if (!ok) oracle_errors.push_back("stale tree seed ring destination");
                }
            }
            return true;
        }
        if (!loop_test || !replica) return true;
        const auto& st = replica->st[rank];
        if (batch.size() == st.dspark_loop.layers.size() * 13) {
            for (size_t k = 0; k < st.dspark_loop.layers.size(); ++k) {
                const auto& layer = st.dspark_loop.layers[k];
                const auto& copy = batch[k * 13];
                uint64_t dst{}, src{}, words{};
                std::memcpy(&dst, copy.kernarg, 8);
                std::memcpy(&src, copy.kernarg + 8, 8);
                std::memcpy(&words, copy.kernarg + 16, 8);
                if (dst != layer.scratch || src != layer.window || words * 4 != 128 * 528)
                    return (*why = "DLoop did not clone the committed ring", false);
                for (uint32_t j = 0; j < 3; ++j) {
                    vjdsparkstraight::QuantArgs q{};
                    vjdsparkattn::BlockStoreArgs b{};
                    std::memcpy(&q, batch[k * 13 + 1 + 4 * j].kernarg, sizeof q);
                    std::memcpy(&b, batch[k * 13 + 4 + 4 * j].kernarg, sizeof b);
                    const uint32_t p = replica->dspark_window.end + j;
                    if (q.row[0].x != st.dspark_loop.hidden[j] || b.rows != 1 || b.pos + 1 != p ||
                        b.block != layer.scratch + (p % 128) * 528)
                        return (*why = "DLoop prepared the wrong draft hidden row or position", false);
                }
            }
            ++prep_ranks;
        }
        for (const auto& d : batch) if (d.kernel_object == st.batch_k.memcpy_u32 && d.kernarg_bytes == 24) {
            uint64_t dst{}, src{};
            std::memcpy(&dst, d.kernarg, 8);
            std::memcpy(&src, d.kernarg + 8, 8);
            auto& kv = simulated_kv[rank];
            if (kv.count(src) && kv.count(dst)) kv[dst] = kv[src];
        }
        return true;
    }
    bool submit_batch_dispatches_verify(uint32_t rank, const std::vector<BatchDispatch>& batch, std::string* why) override {
        return submit_batch_dispatches(rank, batch, why);
    }
    bool download_many(const DownloadRequest* reqs, size_t n, std::string* why) override {
        if (replica) {
            for (size_t j = 0; j < n; ++j) {
                if (!replica->st[0].dspark_readback_va || reqs[j].va != replica->st[0].dspark_readback_va ||
                    reqs[j].rank != replica->ranks[0] || reqs[j].bytes <= 4) continue;
                if (n != replica->ranks.size() + 1)
                    return (*why = "packed proposal must share the status batch", false);
                for (size_t t = 0; t < replica->ranks.size(); ++t)
                    if (reqs[t].rank != replica->ranks[t] || reqs[t].va != replica->st[t].io ||
                        reqs[t].bytes != sizeof(IoBlock))
                        return (*why = "missing rank status in packed proposal readback", false);
                ++batched_proposal_reads;
            }
        }
        return Backend::download_many(reqs, n, why);
    }
    bool download(uint32_t rank, void* dst, uint64_t va, size_t bytes, std::string* why) override {
        if (replica && oracle && va == replica->st[rank].batch_toks_va && bytes % 8 == 0) {
            const size_t stride = bytes >= 128 ? 64 : 8;
            const size_t M = bytes / stride;
            if (M > 1 && M <= 12 && bytes == M * stride) {
                const bool tree = pass_tree;
                auto& tok = pass_tokens;
                std::array<int32_t, 12> parent{}, depth{};
                if (tree && M != pass_rows) return (*why = "tree row count mismatch", false);
                if (tree && adaptive) {
                    // Read IDs from tagged Q8 embeddings actually submitted, not a reconstruction
                    // of builder output. Reject rows whose ancestor path differs from serial truth.
                    const auto src = replica->st[rank].ds41_seed_src_va;
                    for (size_t m = 0; m < M; ++m) {
                        uint16_t id = 0;
                        if (!read(rank, src + m * 160 * 34 + 2, &id, sizeof id) || !id)
                            return (*why = "missing tagged Q8 tree embedding", false);
                        tok[m] = id;
                        depth[m] = int32_t(vjds41tree::depth(pass_anc, m));
                        parent[m] = m ? int32_t(vjds41tree::at_depth(pass_anc, m, depth[m] - 1)) : -1;
                        if (m && (parent[m] < 0 || size_t(parent[m]) >= m)) return (*why = "bad parent", false);
                    }
                    if (tok[0] != cur_anchor || (M >= 5 && cur_b[1] != cur_a[1] &&
                        (tok[4] != cur_b[1] || parent[4] != 1))) oracle_errors.push_back("bad adaptive rows");
                    if (rescue && (M != 3 || tok[1] != cur_a[0] || tok[2] != cur_b[0] || parent[1] || parent[2]))
                        oracle_errors.push_back("root rescue changed the primary or exceeded M=3");
                    if (!rank && M == 12) ++wide_passes;
                } else if (tree) {
                    tok = {cur_anchor, cur_a[0], cur_b[0], cur_a[1], cur_b[1], cur_a[2]};
                    parent = {-1, 0, 0, 1, 2, 3};
                    depth = {0, 1, 1, 2, 2, 3};
                } else {
                    for (size_t m = 0; m < M; ++m) {
                        tok[m] = !m ? cur_anchor : m <= 3 ? cur_a[m - 1] : truth(cur_pos0 + uint32_t(m));
                        parent[m] = int32_t(m) - 1;
                        depth[m] = int32_t(m);
                    }
                }
                if (rank == 0) ++(tree ? tree_passes : M <= 3 ? short_rows : linear_passes);
                std::memset(dst, 0, bytes);
                for (size_t m = 0; m < M; ++m) {
                    bool ok = true;
                    // V2 can verify a suffix without proposing or change the
                    // proposed tail. Predict the fixed target at each position;
                    // only rows through the first mismatch may be committed.
                    if (!linear_truth)
                        for (int x = int(m); x > 0; x = parent[x]) ok = ok && tok[x] == truth(cur_pos0 + uint32_t(depth[x]));
                    const uint32_t pred = ok ? uint32_t(truth(cur_pos0 + uint32_t(depth[m]) + 1u)) : uint32_t(60000 + m);
                    std::memcpy(static_cast<uint8_t*>(dst) + m * stride, &pred, 4);
                }
                return true;
            }
        }
        if (replica && loop_test) {
            const auto& st = replica->st[rank];
            for (const size_t j : st.dspark_loop.heads) {
                vjds41spec::HeadArgs a{};
                std::memcpy(&a, st.launches[j].direct_kernarg, sizeof a);
                if (bytes == a.rows * sizeof(float) && (va == a.x || va == a.w)) {
                    auto* f = static_cast<float*>(dst);
                    std::fill_n(f, a.rows, 0.f);
                    if (rank == 0 && va == a.x && high_conf) f[0] = 40.f;
                    return true;
                }
            }
            if (va == st.batch_toks_va && bytes % 8 == 0) {
                const size_t stride = bytes >= 64 ? 64 : 8;
                const size_t M = bytes / stride;
                if (M > 1 && M <= 6 && bytes == M * stride) {
                    if (rank == 0) ++verify_reads;
                    std::memset(dst, 0, bytes);
                    for (size_t m = 0; m < M; ++m) {
                        uint32_t pred = uint32_t((anchors.empty() ? 5103 : anchors.front()) + 1 + m);
                        if (int(m) == reject) pred += 100;
                        std::memcpy(static_cast<uint8_t*>(dst) + m * stride, &pred, 4);
                    }
                    if (verify_pos && rank == 0) {
                        for (size_t t = 0; t < replica->st.size(); ++t)
                            for (const auto& [_, w] : replica->st[t].ds41_undo)
                                for (uint32_t m = 0; m < M; ++m) {
                                    auto& kv = simulated_kv[t];
                                    const uint64_t live = w.live(verify_pos + m);
                                    kv[live] = 1000 + m;  // model writes performed by dispatched GPU kernels
                                }
                    }
                    return true;
                }
            }
        }
        if (replica && rank == 0 && va == replica->st[rank].dspark_readback_va && bytes > 4) ++combined_reads;
        return MockBackend::download(rank, dst, va, bytes, why);
    }
};

inline constexpr int32_t kTreeTokens = 150;
struct Ds41PrefillSafetyTest {
    static int mri(VmEngine& e, DsparkMock& mock, std::string& why) {
        auto& r = *e.replicas()[0];
        mock.replica = &r;
        mock.plan = &e.plan();
        e.tag_mri_rank_ = 0;
        e.tag_mri_cap_ = 69;
        REQUIRE(mock.kernel(0, "vj_kfd_stamp_realtime", &e.tag_mri_ko_, &why));
        e.tag_mri_va_ = mock.stamp_va = mock.arena(0).alloc(69 * 8, 64, kfd::Tier::HOT);
        REQUIRE(e.tag_mri_va_);
        for (auto& st : r.st) st.has_device_argmax = true;
        serve::GenerateRequest req;
        req.max_tokens = 10;
        setenv("VEGAJET_BATCH_VERIFY_OFF", "1", 1);
        const auto res = e.generate(req, [](auto) { return true; });
        unsetenv("VEGAJET_BATCH_VERIFY_OFF");
        why = res.error;
        REQUIRE(res.finish != serve::FinishReason::Error && mock.anchors.size() >= 3 && mock.mri_samples == 1);
        vj_install_quiesce_signals();
        REQUIRE(!kfd::Device::drain_requested());
        unsigned pieces = 0, at_signal = 0;
        const auto stopped = e.generate(req, [&](auto) {
            ++pieces;
            at_signal = mock.token_groups;
            std::raise(SIGUSR1);
            return true;
        });
        REQUIRE(vj_quiesce_requested() && pieces == 1 && stopped.finish == serve::FinishReason::Stop);
        REQUIRE(kfd::Device::drain_requested());
        REQUIRE(stopped.error.empty() && stopped.completion_tokens == 1 && mock.token_groups == at_signal);
        REQUIRE(e.generate(req, [](auto) { return true; }).completion_tokens == 0);
        REQUIRE(mock.token_groups == at_signal);
        return 0;
    }

    static int dloop(VmEngine& e, DsparkMock& mock, std::string& why) {
        auto& r = *e.replicas()[0];
        mock.replica = &r;
        mock.plan = &e.plan();
        mock.loop_test = true;
        for (auto& st : r.st) {
            st.has_device_argmax = true;
            REQUIRE(st.batch_M == 6 && st.dspark_loop.layers.size() == 3 && !st.ds41_undo.empty());
            // The sizing-only fixture's legacy trunk has no numerical backend.
            // Remove VM fallback math, retaining standalone ring saves, dispatch,
            // verifier readback, acceptance and undo from the real engine.
            for (size_t j = 0; j < st.prog_host.size(); ++j)
                if (!vmplan::is_standalone(e.plan().launches.at(st.op_launch.at(j)).kernel))
                    st.prog_host[j].opcode = vm::GridBarrier;
        }
        serve::GenerateRequest req;
        req.max_tokens = 7;
        setenv("VJ_SPEC_PROF", "1", 1);
        const auto result = e.generate(req, [](auto) { return true; });
        unsetenv("VJ_SPEC_PROF");
        why = result.error;
        REQUIRE(result.finish != serve::FinishReason::Error);
        REQUIRE(mock.anchors == (std::vector<int32_t>{5103, 5106}) && mock.proposal_pos == (std::vector<uint32_t>{0, 3}));
        REQUIRE(mock.prep_ranks == 3 && mock.verify_reads == 1 && result.spec_accepted == 5);
        REQUIRE(r.dspark_profile.dloop_loops == 1 && r.dspark_profile.dloop_accepted == 2 && r.dspark_window.end == 7);
        mock.high_conf = false;
        mock.anchors.clear();
        mock.scalar_pred = 5103;
        req.max_tokens = 5;
        const auto low = e.generate(req, [](auto) { return true; });
        why = low.error;
        REQUIRE(low.finish != serve::FinishReason::Error && mock.prep_ranks == 3);

        // The real M=6 acceptance/undo path at ring wrap. Model the verifier's
        // writes/readback, then execute its emitted save/undo copies in memory.
        mock.anchors = {5103};
        mock.verify_pos = 127;
        const std::vector<int32_t> draft{5104, 5105, 5106, 5107, 5108};
        // One more pass: all predictions match, but a loop in row two
        // must choose the same undo slot as a rejection at that boundary.
        sampling::CommittedLoopGuard guard;
        for (int trial = 0; trial <= 6; ++trial) {
            const int rej = trial == 6 ? 2 : trial;
            mock.reject = trial >= 5 ? -1 : rej;
            if (trial == 6) {
                e.opt_.detokenize = [](int32_t t) { return std::to_string(t - 5093) + ", "; };
                for (int i = 1; i <= 10; ++i) REQUIRE(!guard.masked.append(std::to_string(i) + ", "));
                r.loop_guard = &guard;
            }
            REQUIRE(e.reset_sequence(r, &why));
            r.dspark_window = {mock.verify_pos, 5102, 5103};
            for (size_t t = 0; t < r.st.size(); ++t) {
                auto& kv = mock.simulated_kv[t];
                kv.clear();
                for (const auto& [_, w] : r.st[t].ds41_undo)
                    for (uint32_t m = 0; m < 6; ++m) {
                        kv[w.live(mock.verify_pos + m)] = 100 + m;
                        kv[w.saved(m)] = 0xdead;
                    }
            }
            std::vector<int32_t> accepted;
            int32_t bonus = -1;
            REQUIRE(e.step_batch(r, 5103, draft, mock.verify_pos, &accepted, &bonus, &why));
            REQUIRE(r.last_verify_batched && accepted == std::vector<int32_t>(draft.begin(), draft.begin() + rej));
            REQUIRE(r.dspark_window.end == mock.verify_pos + 1 + uint32_t(rej));
            REQUIRE(r.dspark_window.consumed == (rej ? draft[rej - 1] : 5103));
            REQUIRE(r.dspark_window.predicted == bonus && bonus == 5104 + rej + (trial < 5 ? 100 : 0));
            for (size_t t = 0; t < r.st.size(); ++t)
                for (const auto& [_, w] : r.st[t].ds41_undo)
                    for (uint32_t m = 0; m < 6; ++m)
                        REQUIRE(mock.simulated_kv[t].at(w.live(mock.verify_pos + m)) == (m <= uint32_t(rej) ? 1000 : 100) + m);
        }
        r.loop_guard = nullptr;
        vj_install_quiesce_signals();
        e.opt_.tokenize = [](const auto&) { return std::vector<int32_t>{7, 8, 9}; };
        mock.interrupt_prefill = true;
        const auto before = mock.token_groups;
        const auto halted = e.generate(req, [](auto) { return true; });
        why = halted.error;
        REQUIRE(vj_quiesce_requested() && halted.finish == serve::FinishReason::Stop && halted.error.empty());
        REQUIRE(halted.completion_tokens == 0 && mock.token_groups == before + 1);
        std::puts("Loop undo clipped to row two; prefill SIGUSR1 stopped before second token");
        return 0;
    }

    // W88: real generate() through step_batch / prefill_chunk with the oracle target. Returns the emitted stream.
    static int tree(VmEngine& e, DsparkMock& mock, bool tree_on, std::vector<int32_t>* out, std::string& why,
                    bool round_v2 = false) {
        auto& r = *e.replicas()[0];
        mock.replica = &r;
        mock.plan = &e.plan();
        mock.oracle = true;
        mock.linear_truth = round_v2;
        mock.adaptive = ds41tree::prose_tree_on();
        mock.rescue = ds41tree::root_rescue_on();
        for (auto& st : r.st) {
            st.has_device_argmax = true;
            REQUIRE(st.batch_M == (mock.adaptive ? 12u : 6u) && st.dspark_ids.size() >= 3u);
            if (mock.adaptive) {
                unsigned top2 = 0;
                for (const auto& op : st.standalone) {
                    if (op.symbol != "vj_dspark_markov_step_top2_v3" && op.symbol != "vj_dspark_markov_conf_top2") continue;
                    vjdsparkv3::MarkovStepV3Args a{};
                    const auto& args = st.standalone_args->at(&op - st.standalone.data());
                    REQUIRE(args.size() >= sizeof a);
                    std::memcpy(&a, args.data(), sizeof a);
                    REQUIRE(a.reserved == st.dspark_tree_b_va + 4u * top2 && !a.bias_out);
                    ++top2;
                }
                REQUIRE(top2 == 2 && st.ds41_tree.rows == 12);
            }
            REQUIRE(st.ds41_tree.ready == tree_on && (st.dspark_tree_twins == (tree_on ? 2u : 0u)));
            REQUIRE(tree_on ? st.dspark_tree_b_va != 0 : st.dspark_tree_b_va == 0);
            for (size_t j = 0; j < st.prog_host.size(); ++j)
                if (!vmplan::is_standalone(e.plan().launches.at(st.op_launch.at(j)).kernel))
                    st.prog_host[j].opcode = vm::GridBarrier;
        }
        // The first target token comes from the scalar prompt step (5103 at pos 1); the oracle continues it.
        serve::GenerateRequest req;
        req.max_tokens = kTreeTokens;  // crosses the 128-slot window-ring wrap
        if (round_v2) {
            // No replay on one peer must refuse Hybrid before the first prompt dispatch.
            auto& replay = r.st.back().dspark_replay.launches;
            auto saved = std::move(replay);
            replay.clear();
            const auto refused = e.generate(req, [](auto) { return true; });
            replay = std::move(saved);
            REQUIRE(refused.finish == serve::FinishReason::Error && mock.token_groups == 0);
            REQUIRE(refused.error.find("DSpark replay") != std::string::npos);
            // A smaller peer cap is usable: all ranks must run the same M<=4.
            r.st.back().hybrid_verify_rows = 4;
        }
        std::vector<int32_t> toks;
        const auto res = e.generate(req, [&](std::string_view piece) {
            toks.push_back(static_cast<int32_t>(std::strtol(std::string(piece).c_str(), nullptr, 10)));
            // Single prompt token: each emitted root advances the oracle even on an unpaid suffix cycle.
            if (round_v2) mock.cur_pos0 = static_cast<uint32_t>(toks.size());
            return serve::SinkResult(true);
        });
        why = res.error;
        REQUIRE(res.finish != serve::FinishReason::Error);
        for (const auto& err : mock.oracle_errors) std::fprintf(stderr, "oracle: %s\n", err.c_str());
        REQUIRE(mock.oracle_errors.empty());
        REQUIRE(toks.size() == size_t(kTreeTokens));
        if (round_v2) {
            const auto& hist = r.dspark_profile.histogram;
            REQUIRE(hist[3] && std::all_of(hist.begin() + 4, hist.end(), [](auto n) { return !n; }));
        }
        std::printf("W88 tree=%d: verify passes tree=%u linear=%u, tree steps=%llu fallbacks=%llu branchB=%llu, "
                    "commits=%u rope=%u csa=%u idx=%u undo_copies=%u short_rows=%u spec_verified=%llu accepted=%llu\n",
                    int(tree_on), mock.tree_passes, mock.linear_passes, (unsigned long long)r.tree_steps,
                    (unsigned long long)r.tree_fallbacks, (unsigned long long)r.tree_branch_b, mock.commit_dispatches,
                    mock.tree_rope, mock.tree_csa, mock.tree_idx, mock.undo_copies, mock.short_rows,
                    (unsigned long long)res.spec_verified, (unsigned long long)res.spec_accepted);
        if (tree_on) {
            REQUIRE(mock.tree_passes > 0 && r.tree_steps == mock.tree_passes);
            if (mock.rescue) {
                REQUIRE(mock.linear_passes && !mock.wide_passes && !mock.rescued_second);
            } else if (mock.adaptive) {
                std::printf("adaptive: M12 passes=%u depth-2 rescues=%u\n", mock.wide_passes, mock.rescued_second);
                REQUIRE(mock.wide_passes && mock.rescued_second);
            } else REQUIRE(mock.linear_passes == 0 && r.tree_fallbacks == 0);
            REQUIRE(r.tree_branch_b > 0 && mock.commit_dispatches > 0 && mock.undo_copies == 0);
            REQUIRE(mock.tree_rope == mock.tree_csa && mock.tree_rope > 0);
            if (ds41hot::verify_template_cache_on()) {
                REQUIRE(r.ds41_verify_templates);
                bool cached = false;
                for (const auto& entry : r.ds41_verify_templates->full) {
                    if (!entry.valid || entry.keys.empty() || !entry.keys[0].tree_anc) continue;
                    if (!mock.adaptive && entry.keys[0].tree_anc != 0x2b150b050301ull) continue;
                    auto linear = entry.keys[0];
                    linear.tree_anc = 0;
                    REQUIRE(!(linear == entry.keys[0]));
                    cached = true;
                }
                REQUIRE(cached);
            }
        } else {
            REQUIRE(mock.tree_passes == 0 && mock.linear_passes > 0 && r.tree_steps == 0 && mock.commit_dispatches == 0);
        }
        *out = std::move(toks);
        if (round_v2) {
            // Make scalar TargetSeed the unambiguous winner, even on paid
            // probes. The mock scalar head increments independently of drafts.
            setenv("VJ_DS41_DEPTH_GOV_RAW_STEP", "1", 1);
            setenv("VJ_DS41_DEPTH_GOV_RAW_MS", "1", 1);
            setenv("VJ_DS41_DEPTH_GOV_REPROBE", "8", 1);
            mock.anchors.clear();
            mock.scalar_pred = 5103;
            REQUIRE(e.reset_sequence(r, &why));
            req.max_tokens = 11;
            std::vector<int32_t> raw;
            const auto result = e.generate(req, [&](std::string_view piece) {
                raw.push_back(std::stoi(std::string(piece)));
                return serve::SinkResult(true);
            });
            why = result.error;
            REQUIRE(result.finish != serve::FinishReason::Error && raw.size() == 11);
            for (int32_t j = 0; j < 11; ++j) REQUIRE(raw[j] == 5103 + j);
            REQUIRE(mock.anchors == (std::vector<int32_t>{5103, 5111}));
            REQUIRE(r.dspark_window.end == 11 && r.dspark_window.predicted == raw.back());
        }
        return 0;
    }

    // Confidence-gated dynamic draft depth end-to-end: low-confidence prose tails truncate to K_min (M=3),
    // high-confidence stretches keep full K=5 (M=6, or available slots), K_min=3 floor and the
    // VJ_DS41_DSPARK_DYN_DEPTH=0 kill switch restore full depth, while every mode commits the identical token stream.
    static int dyn_scenario(VmEngine& e, DsparkMock& mock, const std::vector<float>& logits,
                            const char* kmin, const char* pmin, const char* dyn, uint32_t expect_k,
                            bool expect_trunc, std::vector<int32_t>* out, std::string& why) {
        auto& r = *e.replicas()[0];
        mock.replica = &r;
        mock.plan = &e.plan();
        mock.active = true;
        for (auto& st : r.st) st.has_device_argmax = true;
        unsetenv("VJ_DS41_DSPARK");
        unsetenv(spec_cascade::kDsparkDynDepthEnv);
        unsetenv(spec_cascade::kDsparkKMinEnv);
        unsetenv(spec_cascade::kDsparkPMinEnv);
        unsetenv("VJ_SPEC_PROF");
        unsetenv("VEGAJET_BATCH_VERIFY_OFF");
        setenv("VJ_DS41_DSPARK", "1", 1);
        if (dyn) setenv(spec_cascade::kDsparkDynDepthEnv, dyn, 1);
        if (kmin) setenv(spec_cascade::kDsparkKMinEnv, kmin, 1);
        if (pmin) setenv(spec_cascade::kDsparkPMinEnv, pmin, 1);
        setenv("VJ_SPEC_PROF", "1", 1);
        setenv("VEGAJET_BATCH_VERIFY_OFF", "1", 1);
        mock.conf_logits = logits;
        mock.anchors.clear();
        mock.proposal_pos.clear();
        mock.combined_reads = mock.batched_proposal_reads = 0;
        mock.scalar_pred = 5103;
        mock.verify_pos = 0;
        mock.reject = -1;
        mock.loop_test = false;
        REQUIRE(e.reset_sequence(r, &why));
        serve::GenerateRequest req;
        req.max_tokens = 13;
        std::vector<int32_t> toks;
        const auto res = e.generate(req, [&](std::string_view piece) {
            toks.push_back(static_cast<int32_t>(std::strtol(std::string(piece).c_str(), nullptr, 10)));
            return serve::SinkResult(true);
        });
        why = res.error;
        REQUIRE(res.finish != serve::FinishReason::Error);
        REQUIRE(r.dspark_profile.submissions > 0u);
        unsigned long long total = 0;
        for (auto h : r.dspark_profile.histogram) total += h;
        REQUIRE(total == r.dspark_profile.submissions);
        REQUIRE(r.dspark_profile.histogram[expect_k] == r.dspark_profile.submissions);
        const bool conf_enabled = !(dyn && std::strcmp(dyn, "0") == 0);
        if (conf_enabled) {
            REQUIRE(r.dspark_profile.conf_samples > 0u && r.dspark_profile.conf_sum > 0.0);
            REQUIRE(r.dspark_profile.conf_steps == r.dspark_profile.submissions);
            REQUIRE(r.dspark_profile.conf_truncated == (expect_trunc ? r.dspark_profile.submissions : 0ull));
        } else {
            REQUIRE(r.dspark_profile.conf_samples == 0u && r.dspark_profile.conf_truncated == 0u);
        }
        *out = std::move(toks);
        return 0;
    }

    static int dyn_depth(VmEngine& e, DsparkMock& mock, std::string& why) {
        auto& r = *e.replicas()[0];
        const uint32_t slots = static_cast<uint32_t>(r.st[0].dspark_ids.size());
        REQUIRE(slots >= 2u && slots <= 5u);
        const uint32_t full_k = std::min<uint32_t>(slots, 5u);
        const auto logit_of = [](double p) { return static_cast<float>(std::log(p / (1.0 - p))); };
        const std::vector<float> high_logits(5, 4.0f);  // p~0.982 per slot => cumulative > .20 at K=5
        const std::vector<float> low_logits = {logit_of(0.55), logit_of(0.35), logit_of(0.80), logit_of(0.80),
                                               logit_of(0.80)};  // .55*.35=.1925 < .20 => tail cut
        const std::vector<float> tail_logits(5, -4.0f);         // all slots low => K_min floor
        std::vector<int32_t> high, low, floor3, killed;
        // Default ON under VJ_DS41_DSPARK=1 (no explicit DYN_DEPTH/K_MIN/P_MIN): p_min=.20, K_min=2.
        REQUIRE(dyn_scenario(e, mock, high_logits, nullptr, nullptr, nullptr, full_k, false, &high, why) == 0);
        REQUIRE(dyn_scenario(e, mock, low_logits, nullptr, nullptr, nullptr, 2u, full_k > 2u, &low, why) == 0);
        // Explicit K_MIN=3 floor: low-confidence tails keep 3 slots (M=4) or the full draft when fewer exist.
        REQUIRE(dyn_scenario(e, mock, tail_logits, "3", "0.20", nullptr, 3u, full_k > 3u, &floor3, why) == 0);
        // Kill switch: VJ_DS41_DSPARK_DYN_DEPTH=0 restores full width even with a p_min present.
        REQUIRE(dyn_scenario(e, mock, tail_logits, nullptr, "0.20", "0", full_k, false, &killed, why) == 0);
        REQUIRE(high.size() == 13u && low == high && floor3 == high && killed == high);
        REQUIRE(low.front() == 5103);
        unsetenv("VJ_DS41_DSPARK");
        unsetenv(spec_cascade::kDsparkDynDepthEnv);
        unsetenv(spec_cascade::kDsparkKMinEnv);
        unsetenv(spec_cascade::kDsparkPMinEnv);
        unsetenv("VJ_SPEC_PROF");
        unsetenv("VEGAJET_BATCH_VERIFY_OFF");
        return 0;
    }

    static int run(VmEngine& e, DsparkMock& mock, std::string& why) {
        auto& r = *e.replicas()[0];
        mock.replica = &r;
        mock.plan = &e.plan();
        mock.active = true;
        for (auto& st : r.st) st.has_device_argmax = true;
        REQUIRE(r.st[0].ds41_verify);
        int32_t next = -1;
        uint32_t pos = 0;
        REQUIRE(e.prefill_batch(r, {7, 15255}, &pos, &next, &why));
        REQUIRE(next == 5103 && pos == 2 && mock.prompt == 1 && mock.target == 1);
        const auto propose = [&] {
            return e.run_token_program(r, next, pos - 1, nullptr, &why, false, false, true) &&
                   mock.anchors.back() == next;
        };
        REQUIRE(!e.run_token_program(r, 15255, pos - 1, nullptr, &why, false, false, true));
        why.clear();
        REQUIRE(mock.anchors.empty() && propose());
        setenv("VEGAJET_BATCH_VERIFY_OFF", "1", 1);
        mock.scalar_pred = next + 1;
        std::vector<int32_t> accepted;
        REQUIRE(e.step_batch(r, next, {next + 1, next + 99}, pos, &accepted, &next, &why));
        unsetenv("VEGAJET_BATCH_VERIFY_OFF");
        REQUIRE(!r.last_verify_batched && accepted.size() == 1);
        pos += 2;
        REQUIRE(propose());
        REQUIRE(e.reset_sequence(r, &why));
        REQUIRE(!propose());
        why.clear();
        mock.anchors.clear();
        mock.scalar_pred = 5103;
        serve::GenerateRequest req;
        req.max_tokens = int32_t(r.st[0].dspark_ids.size()) + 3;
        setenv("VEGAJET_BATCH_VERIFY_OFF", "1", 1);
        const auto res = e.generate(req, [](auto) { return true; });
        unsetenv("VEGAJET_BATCH_VERIFY_OFF");
        why = res.error;
        REQUIRE(res.finish != serve::FinishReason::Error);
        REQUIRE(mock.anchors.size() >= 2 && mock.anchors[0] == 5103);
        REQUIRE(mock.anchors[1] == 5104 + int32_t(r.st[0].dspark_ids.size()));
        REQUIRE(mock.combined_reads == mock.anchors.size());
        REQUIRE(mock.batched_proposal_reads == (r.st[0].dspark_v3_readback ? mock.combined_reads : 0u));
        mock.combined_reads = mock.batched_proposal_reads = 0;
        mock.anchors.clear();
        mock.scalar_pred = 5103;
        req.max_tokens = 5;
        setenv("VEGAJET_BATCH_VERIFY_OFF", "1", 1);
        setenv("VEGAJET_DSPARK_P_MIN", "0.9", 1);  // the mock's zero logits keep exactly one candidate
        setenv("VJ_SPEC_PROF", "1", 1);
        setenv("VJ_DS41_DSPARK_TRACE", "1", 1);
        const auto gated = e.generate(req, [](auto) { return true; });
        unsetenv("VEGAJET_BATCH_VERIFY_OFF");
        unsetenv("VEGAJET_DSPARK_P_MIN");
        unsetenv("VJ_SPEC_PROF");
        unsetenv("VJ_DS41_DSPARK_TRACE");
        why = gated.error;
        REQUIRE(gated.finish != serve::FinishReason::Error);
        REQUIRE(mock.anchors == (std::vector<int32_t>{5103, 5105}));
        REQUIRE(mock.combined_reads == 2 && r.dspark_profile.submissions == 2);
        REQUIRE(mock.batched_proposal_reads == (r.st[0].dspark_v3_readback ? 2u : 0u));
        REQUIRE(r.dspark_profile.histogram[1] == 2 && r.dspark_profile.accepted == 2 && gated.spec_accepted == 2);
        REQUIRE(r.dspark_profile.candidates > r.dspark_profile.kept);
        return 0;
    }
};
}

static Ds41Spec fake_spec(uint32_t block_size) {
    Ds41Spec S;
    S.toggles.dspark = true;
    S.cfg.n_layers = 40;
    S.cfg.n_mtp_layers = 3;
    S.cfg.dspark_block_size = block_size;
    S.cfg.window_size = 128;
    S.cfg.rope_theta = 10000;
    S.cfg.rope_factor = 16;       // backbone YaRN block (must NOT leak into DSpark)
    S.cfg.original_seq_len = 65536;
    S.cfg.beta_fast = 32;
    S.cfg.beta_slow = 1;
    S.cfg.swiglu_limit = 10.0;
    S.cfg.route_scale = 1.5;
    S.cfg.norm_eps = 1e-20;
    S.hidden = 5120;
    S.heads = 64;
    S.head_dim = 512;
    S.rope = 64;
    S.q_lora = 1280;
    S.o_lora = 1024;
    S.o_groups = 8;
    S.window = 128;
    S.hc = 4;
    S.hc_iters = 20;
    S.hc_eps = 1e-6f;
    S.top_k = 6;
    S.n_experts = 136;
    S.mtp_top_k = 3;
    S.mtp_n_experts = 128;
    S.norm_topk_prob = true;
    S.swiglu_limit = 10.0f;
    S.route_scale = 1.5f;
    S.vocab = 129280;
    S.dspark_markov_rank = 256;
    S.dspark_noise_token_id = 128799;
    S.dspark_target_layer_ids = {37, 38, 39};
    S.cand_block_size = 8;
    S.cand_topk_blocks = 2048;
    S.candidate_source = -1;
    for (int id = 0; id < 40; ++id) {
        Ds41LayerSpec L;
        L.id = id;
        L.t["attn_norm.weight"] = {};
        S.layers.push_back(L);
        S.selection_backbone.push_back(id);
    }
    for (int id = 0; id < 3; ++id) {
        Ds41LayerSpec L;
        L.id = id;
        L.mtp = true;
        L.t["attn_norm.weight"] = {};
        S.layers.push_back(L);
        S.selection_mtp.push_back(id);
    }
    return S;
}

static int run(bool sharded, const char* shortlist_path = nullptr, bool straight = false,
               ve::ProposalEvidence* reference = nullptr, bool ultra = false, const char* mode = nullptr,
               std::vector<int32_t>* tree_stream = nullptr, unsigned* short_rows = nullptr) {
    std::string why;
    const bool v2 = mode && std::strcmp(mode, "--ultra-v2") == 0;
    const bool shard = mode && std::strcmp(mode, "--shard-v3") == 0;
    const bool full = mode && std::strcmp(mode,"--full-v3")==0;
    const bool tree_mode = mode && std::strncmp(mode, "--tree", 6) == 0;  // "--tree" (TREE=1) / "--tree-off" (TREE=0)
    const bool v3 = full || shard || tree_mode || (mode && std::strcmp(mode, "--ultra-v3") == 0);
    const bool v4 = v3 && ds41_toggles_from_env().dspark_v4;
    const bool v5 = v3 && ds41_toggles_from_env().dspark_ultra_v5;
    const bool v6 = v3 && !v4 && !shard && ds41_toggles_from_env().dspark_ultra_v6;
    auto S = fake_spec(5);
    if (tree_mode) S.toggles.fuse_rope_ring = true;  // backbone too: the live (BEST_DS41_ENV) attention structure
    if (sharded) {
        S.toggles.shard_attn_tp3 = S.toggles.woa_w4 = true;
        S.n_experts = 384; // configured capacity; the pack retains only 136
    }
    auto plan = lower_ds41(S, Ds41Recipe::DTrunkW4, 3);
    for (auto& m : plan.missing) std::fprintf(stderr, "%s\n", m.capability.c_str());
    REQUIRE(plan.complete());
    REQUIRE(plan.shard_attn_tp3 == sharded);
    if (sharded) {
        // Sizing-only mock has no uploaded scale planes for standalone trunk/head.
        // Keep their VM equivalents, but use the production ZERO_VM draft and
        // feed one backbone router from its capacity-sized standalone logits.
        S.toggles.zero_vm_blocks = S.toggles.trunk_gemv = true;
        S.toggles.hc_fused = S.toggles.k7_moe = S.toggles.ring_fuse = true;
        S.toggles.dspark_straight = straight && !ultra;
        S.toggles.dspark_ultra_draft = ultra;
        S.toggles.dspark_ultra_v2 = v2;
        S.toggles.dspark_ultra_v3 = v3;
        S.toggles.dspark_markov_conf = v3 && vmplan::ds41_toggles_from_env().dspark_markov_conf;
        if (tree_mode) S.toggles.fuse_rope_ring = true;  // the live (BEST_DS41_ENV) attention structure
        if (shard) {
            S.toggles.dspark_shard_attn = true;
            setenv("VJ_DS41_SHARD_ATTN_24_16_24", "0", 1);
            REQUIRE(!lower_ds41(S, Ds41Recipe::DTrunkW4, 3).complete());
            setenv("VJ_DS41_SHARD_ATTN_24_16_24", "1", 1);
        }
        auto prod = lower_ds41(S, Ds41Recipe::DTrunkW4, 3);
        if (shard) {
            REQUIRE(prod.complete());
            plan.shard_attn_layers = prod.shard_attn_layers;
            for (int l = 40; l <= 42; ++l) REQUIRE(plan.is_shard_attn_layer(l));
        }
        if (ultra) {
            auto unsupported = S;
            unsupported.toggles.dspark_head_q2 = unsupported.toggles.dspark_q2_experts = true;
            unsupported.toggles.dspark_w4_mtp = true;
            unsupported.toggles.dspark_max_experts = 2;
            const auto refuses = lower_ds41(unsupported, Ds41Recipe::DTrunkW4, 3);
            bool head = false, experts = false;
            for (const auto& m : refuses.missing) {
                head |= m.capability.find("DSpark ultra: VJ_DS41_DSPARK_HEAD_Q2") == 0;
                experts |= m.capability.find("DSpark ultra: VJ_DS41_DSPARK_Q2_EXPERTS") == 0;
            }
            REQUIRE(!refuses.complete() && head && experts);
        }
        Launch logits;
        for (const auto& l : prod.launches)
            if (l.layer == 0 && l.tag == "router_logits") logits = l;
        REQUIRE(logits.io.size() == 1);
        logits.io[0] = "packed_lg<fr";
        std::vector<Launch> combined;
        for (auto l : plan.launches) {
            if (l.layer == 0)
                for (auto& io : l.io) if (io == "lg<fr") io = "!lg<fr";
            if (l.layer == 0 && l.tag == "router") {
                combined.push_back(logits);
                l.io[0] = "ids,wt<packed_lg";
            }
            if (l.layer < 40) combined.push_back(l);
            else if (l.layer == 40 && l.tag == "mtp_main_proj")
                for (const auto& d : prod.launches) if (d.layer >= 40) combined.push_back(d);
        }
        plan.launches.swap(combined);
    }
    auto expanded = plan;
    REQUIRE(expand_dspark(expanded, &why));
    auto flow = vmflow::analyze(expanded, expanded.host_writes);
    for (const auto& error : flow.errors) std::fprintf(stderr, "%s\n", error.c_str());
    REQUIRE(flow.errors.empty());
    REQUIRE(expanded.launches.size() + 2 <= 2048);
    auto limited = plan;
    REQUIRE(expand_dspark(limited, &why, 4));
    auto limited_flow = vmflow::analyze(limited, limited.host_writes);
    for (const auto& error : limited_flow.errors) std::fprintf(stderr, "%s\n", error.c_str());
    REQUIRE(limited_flow.errors.empty());
    unsigned kv = 0, kv_packets = 0, outputs = 0, attn = 0, attn_packets = 0, seed = 0, seed_vm = 0, proposals = 0, vm = 0;
    for (const auto& l : limited.launches) {
        if (l.tag == "mtp_block_store" || l.tag == "mtp_block_store_batch") {
            ++kv_packets;
            kv += l.ops.size();
        } else if (v3 && l.attrs.count("draft_only")) {
            for (const auto op : l.ops) if (op == vm::PagedKvStore) ++kv;
        }
        if (l.tag == "mtp_argmax" || l.tag == "mtp_markov_step") ++outputs;
        if (l.tag == "mtp_attention" || l.tag == "mtp_attention_batch") {
            ++attn_packets;
            attn += l.ops.size();
        }
        if (l.attrs.count("verify_seed")) {
            ++seed;
            seed_vm += !is_standalone(l.kernel);
        }
        if (l.attrs.count("draft_only")) {
            ++proposals;
            if (!is_standalone(l.kernel)) ++vm;
        }
    }
    REQUIRE(kv == 15 && kv_packets == (v3 ? 0u : ultra ? 3u : 15u));
    REQUIRE(attn == 13 && attn_packets == (ultra ? 3u : 13u) && outputs == 3 && seed > 0);
    REQUIRE(limited.launches.size() < expanded.launches.size());
    std::printf("DSpark sharded=%d straight=%d ultra=%d: full=%zu M4=%zu seeds=%u (VM=%u) proposal=%u (VM=%u)\n",
                int(sharded), int(straight), int(ultra), expanded.launches.size(), limited.launches.size(), seed, seed_vm, proposals, vm);
    if (sharded) REQUIRE(seed_vm == (straight ? 0u : 4u) && vm == (straight ? 0u : 76u) &&
                         proposals + unsigned(S.toggles.dspark_markov_conf) == (shard ? 56u : v3 ? 53u : v2 ? 74u : ultra ? 68u : straight ? 212u : 255u));
    if (shard || full) proposals += 2;  // M6: two more Markov steps
    if (v4) proposals -= 14;  // lookup, collapse, four local pairs per layer
    blueprint::Description desc;
    desc.blueprint = "vj-sub4-pack";
    desc.arch = "deepseek_v4";
    auto& D = desc.dims;
    D.n_layers = 40; D.nextn_layers = 3; D.d_model = S.hidden; D.vocab = S.vocab;
    D.n_q_heads = S.heads; D.n_kv_heads = 1; D.swa_window = 128;
    D.head_dim = D.kv_lora = D.v_head_dim = 512; D.q_lora = 1280;
    D.qk_rope = D.rope_dims = 64; D.qk_nope = 448;
    D.hc_streams = 4; D.hc_rank = 24; D.expert_ff = D.shared_ff = 2048;
    D.n_experts = S.n_experts; D.top_k = S.top_k; D.rms_eps = 1e-20f;
    desc.mixer.assign(40, blueprint::Mixer::Mla);
    desc.ffn.assign(40, blueprint::Ffn::Moe);
    desc.sliding.assign(40, true);
    desc.sparse_indexer.assign(40, false);
    desc.swiglu_clamp_exp.assign(43, 10.f);
    desc.swiglu_clamp_shexp.assign(43, 10.f);
    std::vector<universal::TensorSpec> tensors;
    auto add = [&](std::string name, uint64_t cols, uint64_t rows = 0, unsigned experts = 0) {
        universal::TensorSpec t;
        t.name = name; t.role = universal::classify_tensor(name);
        t.disk_type = 0; t.experts = experts;
        t.shape = {cols};
        if (rows) t.shape.push_back(rows * std::max(1u, experts));
        if (name.find("attn_o_a.weight") != std::string::npos) {
            t.bf16_weight_image = !sharded;
            t.fp8_native_weight = t.woa_w4_weight = sharded;
            t.scale_block_rows = t.scale_block_cols = 32;
        }
        tensors.push_back(t);
        blueprint::TensorSpec b;
        b.name = name; b.shapes.push_back(t.shape); desc.tensors.push_back(b);
    };
    add("token_embd.weight", S.hidden, S.vocab);
    add("output.weight", S.hidden, S.vocab);
    add("output_norm.weight", S.hidden);
    blueprint::TableSpec table;
    table.tensor = "token_embd.weight"; table.rows = S.vocab; table.row_elems = S.hidden; table.purpose = "embed";
    desc.tables.push_back(table);
    for (int layer = 0; layer < 43; ++layer) {
        auto p = "blk." + std::to_string(layer) + ".";
        unsigned n = layer < 40 ? 136u : S.mtp_n_experts;
        for (auto site : {"attn", "ffn"}) {
            add(p + "hc_" + site + "_fn.weight", 20480, 24);
            add(p + "hc_" + site + "_scale.weight", 3);
            add(p + "hc_" + site + "_base.weight", 24);
            add(p + site + "_norm.weight", 5120);
        }
        add(p+"attn_q_a.weight", 5120, 1280);
        add(p+"attn_q_a_norm.weight", 1280);
        add(p+"attn_q_b.weight", 1280, 32768);
        add(p+"attn_kv.weight", 5120, 512);
        add(p+"attn_kv_norm.weight", 512);
        add(p+"attn_sinks.weight", 64);
        add(p+"attn_o_a.weight", 4096, 8192);
        add(p+"attn_o_b.weight", 8192, 5120);
        add(p+"ffn_gate_inp.weight", 5120, n);
        add(p+"exp_probs_b.bias", n);
        for (auto role : {"gate","up","down"}) {
            bool down = !std::strcmp(role,"down");
            add(p+"ffn_"+role+"_exps.weight", down ? 2048 : 5120, down ? 5120 : 2048, n);
            add(p+"ffn_"+role+"_shexp.weight", down ? 2048 : 5120, down ? 5120 : 2048);
        }
    }
    add("blk.40.mtp_main_proj.weight", 15360, 5120);
    add("blk.40.mtp_main_norm.weight", 5120);
    add("blk.42.mtp_norm.weight", 5120);
    add("blk.42.mtp_markov_embed.weight", 256, S.vocab);
    add("blk.42.mtp_markov_head.weight", 256, S.vocab);
    add("blk.42.mtp_confidence.weight", 5376, 1);

    // Sparse zeroed Q8_0 row source for the token and noise gathers only.
    char path[] = "dspark-fixture-XXXXXX";
    int fd = mkstemp(path);
    REQUIRE(fd >= 0);
    auto f = fdopen(fd, "wb");
    auto put = [&](auto v) { std::fwrite(&v, sizeof(v), 1, f); };
    put(0x46554747u); put(3u); put(1ull); put(0ull);
    put(17ull); std::fwrite("token_embd.weight", 1, 17, f);
    put(2u); put(5120ull); put(uint64_t(S.vocab)); put(8u); put(0ull);
    std::fflush(f);
    REQUIRE(!ftruncate(fd, 96 + int64_t(S.vocab)*160*34));
    const bool adaptive = tree_mode && ds41tree::prose_tree_on();
    if (adaptive) {
        for (uint16_t id = 3000; id <= 5103; ++id)
            REQUIRE(pwrite(fd, &id, 2, 96 + int64_t(id) * 160 * 34 + 2) == 2);
    }
    std::fclose(f);
    ops::ModelDesc model;
    model.d_model = S.hidden; model.vocab = S.vocab; model.arch = desc.arch;
    model.mixer.assign(40, ops::MixerKind::Mla); model.ffn.assign(40, ops::FfnKind::Moe);
    universal::FormatDecision formats;
    formats.dense = quant::NativeFormat::VJ_Q8_DP4A;
    formats.expert = quant::NativeFormat::VJ_Q3_DOT8;
    auto ex = universal::make_pack_executor(path, desc, model, tensors, formats, 128ull<<30);
    ve::Options o;
    o.tp = 3; o.dp = 1; o.ctx = 256; o.upload_weights = false;
    if (sharded) o.cache_policy = 0x40000000u;  // the live fast VM reduction order
    o.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{7}; };
    o.detokenize = [](int32_t t) { return std::to_string(t); };
    o.plan_override = std::make_shared<const TokenPlan>(plan);
    auto be = std::make_shared<ve::DsparkMock>(3, 64ull<<30, [](const auto&) { return 11; });
    be->active = true;
    for (auto& rank : be->state()) {
        rank.ring.resize(2048);
        rank.q.ring_packets = 2048;
        rank.q.ring_buf.host_ptr = rank.ring.data();
    }
    // Exercise both the default five-proposal plan and the M=4 live budget.
    if (adaptive) setenv("VEGAJET_DS41_VERIFY", "12", 1);
    else if (sharded) setenv("VEGAJET_DS41_VERIFY", full || shard || tree_mode || (mode && std::strcmp(mode, "--dloop") == 0) ? "6" : "4", 1);
    else unsetenv("VEGAJET_DS41_VERIFY");
    dspark::Shortlist shortlist;
    if (shortlist_path) {
        REQUIRE(dspark::load(shortlist_path, &shortlist, &why));
        setenv(dspark::kEnvVar, shortlist_path, 1);
    } else unsetenv(dspark::kEnvVar);
    auto engine = ve::VmEngine::create(*ex, be, o, &why);
    unsetenv(dspark::kEnvVar);
    unlink(path);
    REQUIRE(engine);
    if (tree_mode) {
        std::vector<int32_t> stream;
        if (ve::Ds41PrefillSafetyTest::tree(*engine, *be, std::strcmp(mode, "--tree") == 0, &stream, why,
                                           std::strcmp(mode, "--tree-round-v2") == 0)) return 1;
        if (short_rows) *short_rows = be->short_rows;
        if (tree_stream) *tree_stream = std::move(stream);
        return 0;
    }
    if (mode && !v2 && !v3) {
        if (std::strcmp(mode, "--dloop") == 0) return ve::Ds41PrefillSafetyTest::dloop(*engine, *be, why);
        REQUIRE(!ve::Ds41PrefillSafetyTest::mri(*engine, *be, why));
        be->drained = 0;
        engine.reset();
        REQUIRE(be->drained == 7u);
        std::puts("SIGUSR1: no new step, all three mock ranks drained");
        return 0;
    }
    if (sharded && straight) {
        const auto& st = engine->replicas()[0]->st[0];
        REQUIRE(st.dspark_replay.launches.size() == proposals && st.dspark_replay.vm_words.empty());
        if (v4) {
            REQUIRE(st.dspark_v4_absorbed.size()==14);
            REQUIRE(std::is_sorted(st.dspark_v4_absorbed.begin(),st.dspark_v4_absorbed.end()));
            std::map<std::string,unsigned> executed;
            for (auto li : st.dspark_replay.indices) ++executed[st.xray_launch_symbols.at(li)];
            for (const char* op : {"qkv","attention","woa","router"})
                REQUIRE(executed[std::string("vj_dspark_v4_")+op]==3);
            for (const char* op : {"gu","down"})
                REQUIRE(executed[std::string(v5 ? "vj_dspark_v5_" : "vj_dspark_v4_")+op]==3);
            REQUIRE(executed["vj_dspark_v4_lookup"]==1 && executed["vj_dspark_v4_head"]==1);
            REQUIRE(!executed["vj_dspark_qkv_dense"] && !executed["vj_dspark_woa_prep_v2"] &&
                    !executed["vj_dspark_woa_w4_v2"] && !executed["vj_dspark_f32_v3_batch"]);
            REQUIRE(executed["vj_dspark_v4_ob"]==(shard ? 0u : 3u));
            std::printf("V4 bound proposal: %u -> %zu packets/rank\n",proposals+14,st.dspark_replay.launches.size());
        }
        if (std::getenv("VJ_DSPARK_AUDIT_SCHEDULE")) {
            size_t packet = 0;
            for (const auto& op : st.standalone) {
                const auto& launch = engine->plan().launches.at(op.launch);
                if (launch.attrs.count("draft_only") && !std::binary_search(st.dspark_v4_absorbed.begin(),st.dspark_v4_absorbed.end(),op.launch))
                    std::printf("DSparkAudit %d %zu %d %s %s\n", int(ultra), ++packet, op.layer,
                                launch.tag.c_str(), op.symbol.c_str());
            }
            REQUIRE(packet == proposals);
        }
    }
    // Compare the bound TP3 head+Markov row geometry against a global greedy
    // oracle, including a tie between winners on different ranks.
    const bool sampled_scores = shortlist_path && ve::ds41hot::ds41_verify_env_on("VJ_DS41_SPEC_SAMPLED") &&
        ve::ds41hot::ds41_verify_env_on("VJ_DS41_SPEC_SAMPLED_DSPARK");
    std::vector<uint32_t> domain = shortlist.ids;
    if (!shortlist_path) for (uint32_t id = 0; id < S.vocab; ++id) domain.push_back(id);
    const uint32_t winner1 = domain.at(domain.size() / 2 + 7), winner2 = domain.at(domain.size() - 13);
    auto score = [&](uint32_t id, unsigned slot) {
        const float base = float(id % 19u) * 0.125f;
        const float bias = id == winner1 || id == winner2 ? 99.f - base : float((id + slot) % 17u) * 0.0625f;
        return base + bias;
    };
    uint32_t covered = 0, target_covered = 0, rank = 0, expert_rows = 0;
    std::array<std::pair<float, uint32_t>, 5> winners{};
    std::array<std::vector<uint32_t>, 3> bound_domains;
    for (auto& w : winners) w = {-1.f, UINT32_MAX};
    const auto& bound_plan = engine->plan();
    for (auto& st : engine->replicas()[0]->st) {
        std::set<uint64_t> windows, blocks;
        std::map<int,int> counts, woa;
        int trimmed = 0, draft_routers = 0, standalone_logits = 0;
        const unsigned nout = sharded && !shard && !full ? 3 : 5;
        const unsigned local_heads = shard ? (rank == 1 ? 16 : 24) : 64;
        std::array<uint64_t,5> ob_y{}, attn_y{};
        unsigned reductions = 0;
        if (!rank) REQUIRE(st.dspark_domain == shortlist.ids);
        REQUIRE(bool(st.dspark_base0_va) == sampled_scores && bool(st.dspark_bias0_va) == sampled_scores);
        const unsigned first_head = shard ? (rank == 0 ? 0 : rank == 1 ? 24 : 40) : 0;
        if (shard) for (int l = 40; l <= 42; ++l) {
            const auto weight = [&](const char* role) {
                const auto name = "blk." + std::to_string(l) + "." + role;
                return std::find_if(st.weights.begin(), st.weights.end(), [&](const auto& w) { return w.name == name; });
            };
            const auto qb = weight("attn_q_b.weight"), oa = weight("attn_o_a.weight"), ob = weight("attn_o_b.weight");
            REQUIRE(qb != st.weights.end() && qb->row0 == first_head * 512 && qb->rows == local_heads * 512);
            REQUIRE(oa != st.weights.end() && oa->row0 == first_head / 8 * 1024 && oa->rows == local_heads / 8 * 1024);
            REQUIRE(ob != st.weights.end() && ob->col0 == oa->row0 && ob->cols == oa->rows);
        }
        REQUIRE(st.dspark_ids.size() == nout && st.dspark_confidence.size() == nout);
        const auto markov = std::find_if(st.weights.begin(), st.weights.end(),
            [](const auto& rec) { return rec.name == "blk.42.mtp_markov_head.weight"; });
        const auto full = std::find_if(st.weights.begin(), st.weights.end(),
            [](const auto& rec) { return rec.name == "output.weight"; });
        REQUIRE(markov != st.weights.end() && full != st.weights.end());
        REQUIRE(full->row0 == target_covered && st.logits_n == full->rows);
        target_covered += full->rows;
        REQUIRE(markov->rows == (shortlist_path ? shortlist.rank_count[rank] : full->rows));
        REQUIRE(markov->row0 == (shortlist_path ? 0u : full->row0));
        REQUIRE(markov->bytes == markov->rows * S.dspark_markov_rank * 4);
        if (shortlist_path) {
            // The compact draft head is a per-rank 3-way stripe (10944/10944/10880), never all 32768 rows on rank 0.
            REQUIRE(st.dspark_compact_head.va && st.dspark_compact_head.rows == shortlist.rank_count[rank]);
            REQUIRE(st.dspark_compact_head.row0 == 0u);
            REQUIRE(st.dspark_compact_head.rows * 3u != 32768u * 3u);
        } else {
            REQUIRE(st.dspark_compact_head.va == 0ull);
        }
        std::vector<uint32_t> rowmap(markov->rows);
        if (shortlist_path) {
            REQUIRE(be->download(rank, rowmap.data(), st.dspark_rowmap_va, rowmap.size() * 4, &why));
            REQUIRE(rowmap == shortlist.rank_rows[rank]);
        } else {
            REQUIRE(!st.dspark_rowmap_va);
            for (size_t j = 0; j < rowmap.size(); ++j) rowmap[j] = markov->row0 + j;
        }
        REQUIRE(covered + rowmap.size() <= domain.size());
        REQUIRE(std::equal(rowmap.begin(), rowmap.end(), domain.begin() + covered));
        covered += rowmap.size();
        bound_domains[rank] = rowmap;
        REQUIRE(st.dspark_replay.launches.size() == (sharded ? proposals : st.dspark_replay.indices.size()));
        if (sharded) REQUIRE(st.dspark_replay.vm_words.size() == vm);
        std::vector<vm::VjVmOpDesc> base, bias;
        for (size_t j = 0; j < st.prog_host.size(); ++j) {
            const auto& tag = bound_plan.launches[st.op_launch.at(j)].tag;
            const auto& d = st.prog_host[j];
            if (tag == "mtp_bias" && d.opcode == vm::GemvF32) bias.push_back(d);
            if (tag == "mtp_head_base" && d.opcode == vm::GemvQ8Dp4a) base.push_back(d);
        }
        REQUIRE(bias.size() == (v3 ? 0u : nout) && base.size() == nout);
        unsigned verifies = 0, tiles = 0, moes = 0, local_inter = 0;
        unsigned staged = 0, compact = 0, parts = 0, dense_v2 = 0, v6_ob = 0, v6_woa = 0;
        uint64_t part = 0;
        VjDsparkWoa prep{};
        std::array<vjdsparkstraight::GateUpArgs,5> gate{};
        std::array<vjdsparkstraight::DownArgs,5> down{};
        std::array<uint64_t,5> routed_ids{}, routed_weights{};
        for (size_t j = 0; j < st.standalone.size(); ++j) {
            auto& op = st.standalone[j];
            const auto& launch = bound_plan.launches[op.launch];
            if (v2 && launch.tag == "mtp_bias") {
                REQUIRE(op.symbol == "vj_dspark_markov_v2" && op.grid_x == ((markov->rows+3)/4)*256);
                ++compact;
            }
            if (v3 && launch.tag == "mtp_markov_step") {
                const bool fused = S.toggles.dspark_markov_conf;
                REQUIRE(op.symbol == (fused ? "vj_dspark_markov_conf" : "vj_dspark_markov_step_v3"));
                REQUIRE(op.grid_x == (std::min<uint64_t>(240, (markov->rows+3)/4) + unsigned(fused))*256);
                ++compact;
            }
            if (straight && launch.tag == "mtp_head_base") {
                vjdsparkstraight::DenseArgs a{};
                REQUIRE(op.symbol == "vj_dspark_tile_q8_ffn" && op.kernarg_bytes == sizeof a);
                std::memcpy(&a, st.standalone_args->at(j).data(), sizeof a);
                REQUIRE(a.format == vjdsparkstraight::Q8Ffn && a.m == nout && a.rows == rowmap.size());
                for (unsigned k = 0; k < nout; ++k) REQUIRE(a.row[k].y == base[k].ptr4 && a.w == base[k].ptr0);
                ++tiles;
            } else if (op.symbol == "vj_dspark_qkv_dense") {
                vjdsparkstraight::DenseArgs a[2];
                REQUIRE(ultra && op.kernarg_bytes == sizeof a);
                std::memcpy(a, st.standalone_args->at(j).data(), sizeof a);
                REQUIRE(a[0].m == (op.layer == 42 ? nout : 5u) && a[1].m == 5);
                std::set<uint64_t> inputs, outputs;
                for (unsigned k=0; k<5; ++k) {
                    REQUIRE(inputs.insert(a[1].row[k].x).second && outputs.insert(a[1].row[k].y).second);
                    if (k<a[0].m) REQUIRE(a[0].row[k].x==a[1].row[k].x && outputs.insert(a[0].row[k].y).second);
                }
                tiles += 2;
            } else if (op.symbol == "vj_dspark_v4_qkv") {
                vjdsparkv4::Qkv a{};
                REQUIRE(v4 && op.kernarg_bytes==sizeof a);
                std::memcpy(&a,st.standalone_args->at(j).data(),sizeof a);
                const bool tile = a.q.format==vjdsparkstraight::Q8Halfwave && a.kv.format==vjdsparkstraight::Q8Halfwave;
                REQUIRE(a.norms && a.arrived && op.grid_y==(tile ? 1u : 5u) && a.q.m==(op.layer==42 ? nout : 5));
            } else if (op.symbol == "vj_dspark_qkv_norm") {
                REQUIRE(ultra && op.kernarg_bytes == sizeof(vjdsparkstraight::NormGrid));
                REQUIRE(op.grid_x == op.wg_x*(op.layer == 42 ? 5u + nout : 10u));
            } else if (op.symbol == "vj_dspark_qb_store_v3") {
                vjdsparkv3::QbStoreV3Args a{};
                REQUIRE(v3 && op.kernarg_bytes == sizeof a);
                std::memcpy(&a, st.standalone_args->at(j).data(), sizeof a);
                REQUIRE(a.d.rows == local_heads * 512 && a.d.cols && a.d.m == (op.layer == 42 ? nout : 5u) &&
                        a.d.format == vjdsparkstraight::W4A4);
                REQUIRE(a.s.block && a.s.table && a.s.rows == 5 && a.s.pos == 0);
                REQUIRE(op.grid_x == op.wg_x * ((a.d.rows + 7) / 8 + a.s.rows));
                ++tiles; ++dense_v2;
            } else if (op.symbol == "vj_dspark_v6_ob" || op.symbol == (v4 ? "vj_dspark_v4_ob" : "vj_dspark_ob_hcpost_v3")) {
                if (op.symbol == "vj_dspark_v6_ob") ++v6_ob;
                vjdsparkv3::ObHcPostV3Args a{};
                REQUIRE(v3 && op.kernarg_bytes == sizeof a);
                std::memcpy(&a, st.standalone_args->at(j).data(), sizeof a);
                REQUIRE(a.rows && a.cols && a.m == (op.layer == 42 ? nout : 5u));
                REQUIRE(op.grid_x == op.wg_x * ((a.rows + 7) / 8));
                for (unsigned t = 0; t < a.m; ++t)
                    REQUIRE(a.row[t].x && a.row[t].xs && a.row[t].res && a.row[t].post && a.row[t].comb);
                ++tiles; ++dense_v2;
            } else if (straight && (launch.tag == "mtp_qa" || launch.tag == "mtp_qb" ||
                                    launch.tag == "mtp_ob" || launch.tag == "mtp_block_kv")) {
                vjdsparkstraight::DenseArgs a{};
                REQUIRE(op.kernarg_bytes == sizeof a);
                std::memcpy(&a, st.standalone_args->at(j).data(), sizeof a);
                REQUIRE(a.m == (launch.tag == "mtp_block_kv" || op.layer != 42 ? 5 : nout));
                if (shard && launch.tag == "mtp_ob") {
                    REQUIRE(a.cols == local_heads / 8 * 1024 && a.rows == 5120);
                    for (unsigned q=0; q<a.m; ++q) ob_y[q] = a.row[q].y;
                }
                if ((v2 || v3) && a.format == vjdsparkstraight::W4A4) {
                    REQUIRE(op.symbol == (v3 ? "vj_dspark_tile_w4a4_v3" : "vj_dspark_tile_w4a4_v2"));
                    ++dense_v2;
                }
                std::set<uint64_t> inputs, outputs;
                for (unsigned k = 0; k < a.m; ++k) {
                    inputs.insert(a.row[k].x);
                    outputs.insert(a.row[k].y);
                }
                REQUIRE(inputs.size() == a.m && outputs.size() == a.m);
                ++tiles;
            } else if (straight && launch.tag == "mtp_moe_gu") {
                vjdsparkstraight::GateUpArgs a{};
                if (ultra) {
                    REQUIRE(op.symbol == (v5 ? "vj_dspark_v5_gu" : v4 ? "vj_dspark_v4_gu" : v3 ? "vj_dspark_moe_gu_v3_batch" : "vj_dspark_moe_gu_batch") &&
                            op.kernarg_bytes == 16);
                    uint64_t table; unsigned n;
                    std::memcpy(&table, st.standalone_args->at(j).data(), 8);
                    std::memcpy(&n, st.standalone_args->at(j).data()+8, 4);
                    REQUIRE(n == (op.layer == 42 ? nout : 5u));
                    std::set<uint64_t> inputs, ids, outputs;
                    for (unsigned q=0; q<n; ++q) {
                        REQUIRE(be->download(rank, &a, table+q*sizeof a, sizeof a, &why));
                        REQUIRE(inputs.insert(a.x).second && ids.insert(a.ids).second);
                        REQUIRE(a.ids == routed_ids[q]);
                        gate[q] = a;
                        REQUIRE(outputs.insert(a.eq).second && outputs.insert(a.sq).second);
                    }
                    REQUIRE(op.grid_x == op.wg_x*(v5 ? 4*n : (a.inter/32)*(n*a.top_k+1)));
                    REQUIRE(op.grid_y == (v5 ? a.inter/32 : 1u));
                } else {
                    REQUIRE(op.symbol == "vj_dspark_moe_gu" && op.kernarg_bytes == sizeof a);
                    std::memcpy(&a, st.standalone_args->at(j).data(), sizeof a);
                }
                REQUIRE(a.experts == 128 && a.top_k == 3 && a.dim == 5120 && a.inter % 64 == 0 && a.limit == 10.f);
                REQUIRE(a.gate.expert_w_stride == uint64_t(a.inter) * (a.dim/32) * 12 + 16);
                REQUIRE(a.gate.expert_s_stride == uint64_t(a.inter) * (a.dim/64) * 4);
                if (!local_inter) local_inter = a.inter;
                REQUIRE(a.inter == local_inter);
                ++moes;
            }
            if (op.symbol == "vj_ds41_router_logits") ++standalone_logits;
            if (op.symbol == "vj_router_sqrtsf_topp_r3k6") ++trimmed;
            if (op.symbol == "vj_router_sqrtsf_topp_r2k3") ++draft_routers;
            if (op.symbol == (v4 ? "vj_dspark_v4_router" : "vj_router_sqrtsf_topp_r2k3_batch")) {
                const unsigned tokens = op.layer == 42 ? nout : 5u;
                REQUIRE(ultra);
                if (v4) {
                    vjdsparkv4::Router a{};
                    std::memcpy(&a,st.standalone_args->at(j).data(),sizeof a);
                    REQUIRE(a.route.n==tokens && a.logits.n==tokens);
                    vjdsparkstraight::F32Args f{};
                    REQUIRE(be->download(rank,&f,a.logits.table,sizeof f,&why));
                    const bool tile = f.format==vjdsparkstraight::Workgroup;
                    REQUIRE(op.grid_y==(tile ? 1u : tokens));
                    if (tile) REQUIRE(op.grid_x==op.wg_x*(f.rows+tokens*((f.cols+255)/256)));
                } else REQUIRE(op.grid_y==tokens);
                draft_routers += tokens;
                uint64_t table;
                std::memcpy(&table, st.standalone_args->at(j).data(), 8);
                for (unsigned q=0; q<tokens; ++q) {
                    uint64_t pointers[5];
                    REQUIRE(be->download(rank, pointers, table+80*q, sizeof pointers, &why));
                    routed_ids[q] = pointers[2];
                    routed_weights[q] = pointers[3];
                }
            }
            if (op.symbol == (v5 ? "vj_dspark_v5_down" : v4 ? "vj_dspark_v4_down" : v3 ? "vj_dspark_moe_down_v3_batch" : "vj_dspark_moe_down_batch")) {
                if (v5) REQUIRE(op.grid_x == op.wg_x*(op.layer == 42 ? nout : 5u) && op.grid_y == 5120/8);
                uint64_t table;
                std::memcpy(&table, st.standalone_args->at(j).data(), 8);
                std::set<uint64_t> partials;
                for (unsigned q=0; q<(op.layer == 42 ? nout : 5u); ++q) {
                    auto& d = down[q];
                    REQUIRE(be->download(rank, &d, table+q*sizeof d, sizeof d, &why));
                    REQUIRE(d.ids == routed_ids[q] && d.weights == routed_weights[q]);
                    REQUIRE(d.eq == gate[q].eq && d.es == gate[q].es && d.sq == gate[q].sq && d.ss == gate[q].ss);
                    REQUIRE(partials.insert(d.y).second);
                }
            }
            if (op.symbol == "vj_ds41_hc_post_ar_fused_batch") {
                const bool attention = shard && (reductions % 2 == 0);
                ++reductions;
                REQUIRE(op.kernarg_bytes == 184 && st.dspark_rx && op.bar0_epoch_off == 160);
                uint64_t table;
                std::memcpy(&table, st.standalone_args->at(j).data()+168, 8);
                std::set<uint64_t> residuals;
                for (unsigned q=0; q<(op.layer == 42 ? nout : 5u); ++q) {
                    uint64_t pointers[16];
                    REQUIRE(be->download(rank, pointers, table+168*q, sizeof pointers, &why));
                    REQUIRE(pointers[0] == (attention ? ob_y[q] : down[q].y) && pointers[1] == st.dspark_rx);
                    REQUIRE(residuals.insert(pointers[12]).second);
                    for (unsigned peer=0; peer<3; ++peer) REQUIRE(pointers[2+peer] == engine->replicas()[0]->st[peer].dspark_rx);
                }
            }
            if (op.symbol == "vj_dspark_v4_woa") {
                vjdsparkv4::Woa w{};
                REQUIRE(v4 && op.kernarg_bytes==sizeof w);
                std::memcpy(&w,st.standalone_args->at(j).data(),sizeof w);
                REQUIRE(w.quant.sub4 && w.quant.m==w.dense.queries && op.grid_x==op.wg_x*(w.dense.rows/32));
                for (unsigned q=0; q<w.dense.queries; ++q)
                    REQUIRE(w.dense.x[q]==attn_y[q] && w.quant.row[q].q && w.quant.row[q].scale);
            }
            if (op.symbol == "vj_dspark_woa_prep_v2") {
                REQUIRE((v2 || v3) && op.kernarg_bytes == sizeof prep);
                std::memcpy(&prep, st.standalone_args->at(j).data(), sizeof prep);
                REQUIRE(op.grid_x == 256*((prep.dg/32+7)/8)*prep.queries && op.grid_y == local_heads / 8);
                if (shard && !v4) for (unsigned q=0; q<prep.queries; ++q) REQUIRE(prep.x[q] == attn_y[q]);
                ++staged;
            }
            if (op.symbol == "vj_dspark_v6_woa" || op.symbol == ((v2 || v3) ? "vj_dspark_woa_w4_v2" : "vj_dspark_woa_w4")) {
                if (op.symbol == "vj_dspark_v6_woa") ++v6_woa;
                REQUIRE(ultra && op.kernarg_bytes == sizeof(VjDsparkWoa));
                VjDsparkWoa a{};
                std::memcpy(&a, st.standalone_args->at(j).data(), sizeof a);
                REQUIRE(a.queries == (op.layer == 42 ? nout : 5u) && a.weights);
                REQUIRE(op.wg_x == 256 && op.grid_x == op.wg_x * ((a.rows + 3) / 4) && op.grid_y);
                std::set<uint64_t> inputs, outputs;
                for (unsigned q = 0; q < a.queries; ++q) {
                    REQUIRE(a.x[q] && a.y[q]);
                    if (v2 || v3) REQUIRE(prep.x[q] && a.x[q] == (v4 ? attn_y[q] : prep.y[q]));
                    REQUIRE(inputs.insert(a.x[q]).second && outputs.insert(a.y[q]).second);
                }
                ++woa[op.layer];
            }
            if (op.symbol.find("olora_wo_a_w4_kernel") != std::string::npos) ++woa[op.layer];
            if (op.symbol == "vj_dspark_markov_step_v3" || op.symbol == "vj_dspark_markov_conf") {
                const unsigned k = verifies++;
                REQUIRE(k < nout && v3 && st.dspark_v3_readback);
                if (S.toggles.dspark_markov_conf) {
                    vjdsparkv3::MarkovConfArgs b{};
                    REQUIRE(op.kernarg_bytes == sizeof b);
                    std::memcpy(&b, st.standalone_args->at(j).data(), sizeof b);
                    REQUIRE(b.weight && b.hidden && b.dim == 5120 && b.confidence == st.dspark_confidence[k]);
                } else REQUIRE(op.kernarg_bytes == sizeof(vjdsparkv3::MarkovStepV3Args));
                vjdsparkv3::MarkovStepV3Args a{};
                std::memcpy(&a, st.standalone_args->at(j).data(), sizeof a);
                REQUIRE(a.tp_n == 3 && a.me == rank && a.rows == rowmap.size());
                REQUIRE(a.rowmap == st.dspark_rowmap_va && a.row0 == markov->row0);
                REQUIRE(a.w == markov->va && a.table);
                REQUIRE(a.base_x == base[k].ptr4 && base[k].ptr0 == (shortlist_path ? st.dspark_compact_head.va : full->va));
                REQUIRE(a.rows == base[k].rows);
                if (!k && sampled_scores) REQUIRE(a.base_x == st.dspark_base0_va && a.bias_out == st.dspark_bias0_va);
                else REQUIRE(!a.bias_out);  // no full-shard diagnostic store into the nominal bias scratch
                REQUIRE(a.out_next == st.dspark_readback_va + (1 + k) * 4);
                REQUIRE(st.dspark_confidence[k] == st.dspark_readback_va + (1 + nout + k) * 4);
                REQUIRE(a.out_next && a.me_out && a.token_id_ptr && a.part && a.counter);
                for (uint32_t lr = 0; lr < a.rows; ++lr) {
                    const uint32_t id = a.rowmap ? rowmap[lr] : a.row0 + lr;
                    const auto v = score(id, k);
                    if (v > winners[k].first || (v == winners[k].first && id < winners[k].second)) winners[k] = {v, id};
                }
            }
            if (op.symbol == "vj_dspark_argpart_v2") {
                vjds41spec::HeadArgs h{};
                REQUIRE(v2 && op.grid_x == 256*vjdsparkv2::kParts && op.kernarg_bytes == sizeof h);
                std::memcpy(&h, st.standalone_args->at(j).data(), sizeof h);
                REQUIRE(!h.out_next && h.part && !h.peer_flag[0] && h.ws == st.dspark_rowmap_va);
                part = h.part;
                ++parts;
            }
            if (op.symbol == (v2 ? "vj_dspark_argmax_v2" : "vj_dspark_argmax")) {
                const unsigned k = verifies++;
                REQUIRE(k < nout);
                vjds41spec::HeadArgs h{};
                std::memcpy(&h, st.standalone_args->at(j).data(), sizeof h);
                REQUIRE(h.tp_n == 3 && h.me == rank && h.rows == rowmap.size());
                if (v2) REQUIRE(h.part == part && part && op.grid_x == 256);
                REQUIRE(h.ws == st.dspark_rowmap_va && h.row0 == markov->row0);
                REQUIRE(base[k].rows == h.rows && base[k].ptr4 == h.x);
                if (!k && sampled_scores) REQUIRE(h.x == st.dspark_base0_va && h.w == st.dspark_bias0_va);
                REQUIRE(base[k].ptr0 == (shortlist_path ? st.dspark_compact_head.va : full->va));
                REQUIRE(bias[k].rows == h.rows && bias[k].cols == S.dspark_markov_rank);
                REQUIRE(bias[k].ptr0 == markov->va && bias[k].ptr2 == h.w);
                REQUIRE(h.out_next == st.dspark_readback_va + (1 + k) * 4);
                REQUIRE(st.dspark_confidence[k] == st.dspark_readback_va + (1 + nout + k) * 4);
                for (uint32_t lr = 0; lr < h.rows; ++lr) {
                    const uint32_t id = h.ws ? rowmap[lr] : h.row0 + lr;
                    const auto v = score(id, k);
                    if (v > winners[k].first || (v == winners[k].first && id < winners[k].second)) winners[k] = {v, id};
                }
            }
            if (op.symbol == "vj_dspark_block_store") {
                vjdsparkattn::BlockStoreArgs a{};
                REQUIRE(ultra && op.kernarg_bytes == sizeof a);
                std::memcpy(&a, st.standalone_args->at(j).data(), sizeof a);
                REQUIRE(a.block && a.table && a.rows == 5 && op.grid_x == op.wg_x * a.rows && op.grid_y == 1);
                for (unsigned q = 0; q < a.rows; ++q) REQUIRE(a.kv[q]);
            }
            if (op.symbol == (v4 ? "vj_dspark_v4_attention" : "vj_dspark_attention_v3_batch")) {
                vjdsparkv3::AttentionBatchV3Args a{};
                REQUIRE(v3 && op.kernarg_bytes == sizeof a);
                std::memcpy(&a, st.standalone_args->at(j).data(), sizeof a);
                REQUIRE(a.window && a.block && a.sinks && a.block_rows == 5 && a.scale == 1.f / std::sqrt(512.f));
                REQUIRE(a.heads && a.queries == (op.layer == 42 ? nout : 5u));
                REQUIRE(a.rope_table && a.rope_sign_q == 1 && a.rope_sign_o == -1);
                REQUIRE(a.heads == local_heads);
                const auto sink_name = "blk." + std::to_string(op.layer) + ".attn_sinks.weight";
                const auto sink = std::find_if(st.weights.begin(), st.weights.end(), [&](const auto& w) { return w.name == sink_name; });
                REQUIRE(sink != st.weights.end() && a.sinks == sink->va + 4ull * first_head);
                for (unsigned q=0; q<a.queries; ++q) attn_y[q] = a.query[q].out;
                REQUIRE(op.grid_x == op.wg_x * a.heads && op.grid_y == (v4 ? a.queries : (a.queries + 1) / 2));
                std::set<uint64_t> inputs, outputs;
                for (unsigned q = 0; q < a.queries; ++q) {
                    REQUIRE(a.query[q].q && a.query[q].out);
                    REQUIRE(inputs.insert(a.query[q].q).second && outputs.insert(a.query[q].out).second);
                }
                windows.insert(a.window); blocks.insert(a.block); counts[op.layer] += a.queries;
                continue;
            }
            if (op.symbol == "vj_dspark_attention_batch") {
                vjdsparkattn::BatchArgs a{};
                REQUIRE(ultra && op.kernarg_bytes == sizeof a);
                std::memcpy(&a, st.standalone_args->at(j).data(), sizeof a);
                REQUIRE(a.window && a.block && a.sinks && a.block_rows == 5 && a.scale == 1.f / std::sqrt(512.f));
                REQUIRE(a.heads && a.queries == (op.layer == 42 ? nout : 5u));
                REQUIRE(op.grid_x == op.wg_x * a.heads && op.grid_y == a.queries);
                std::set<uint64_t> inputs, outputs;
                for (unsigned q = 0; q < a.queries; ++q) {
                    REQUIRE(a.query[q].q && a.query[q].out);
                    REQUIRE(inputs.insert(a.query[q].q).second && outputs.insert(a.query[q].out).second);
                }
                windows.insert(a.window); blocks.insert(a.block); counts[op.layer] += a.queries;
                continue;
            }
            if (op.symbol != "vj_dspark_attention") continue;
            REQUIRE(!ultra);
            vm::VjVmOpDesc d{};
            std::memcpy(&d, st.standalone_args->at(j).data(), sizeof d);
            REQUIRE(d.ptr0 && d.ptr1 && d.ptr2 && d.ptr3 && d.ptr4 && d.rows == 5);
            windows.insert(d.ptr1); blocks.insert(d.ptr2); counts[op.layer]++;
        }
        if (sharded) {
            REQUIRE(woa[40]==(ultra ? 1 : 5) && woa[41]==(ultra ? 1 : 5) && woa[42]==(ultra ? 1 : 3));
            REQUIRE(standalone_logits == 1 && trimmed == 40 && draft_routers == 10 + int(nout));
            if (shard) REQUIRE(reductions == 6);
        }
        REQUIRE(windows.size()==3 && blocks.size()==3);
        REQUIRE(counts[40]==5 && counts[41]==5 && counts[42]==int(nout));
        REQUIRE(verifies == nout);
        if (v2) REQUIRE(staged == 3 && compact == nout && parts == nout && dense_v2 == 6);
        if (v3) REQUIRE(staged == 3 && compact == nout && parts == 0);
        REQUIRE(v6_ob == (v6 ? (nout == 5 ? 3u : 2u) : 0u));
        REQUIRE(v6_woa == v6_ob);
        if (straight) REQUIRE(tiles == 13 && moes == (ultra ? 3u : 13u));
        expert_rows += local_inter;
        ++rank;
    }
    if (straight) REQUIRE(expert_rows == D.expert_ff && expert_rows == D.shared_ff);
    REQUIRE(covered == domain.size() && target_covered == S.vocab);
    for (size_t k = 0; k < engine->replicas()[0]->st[0].dspark_ids.size(); ++k) {
        const auto oracle = std::max_element(domain.begin(), domain.end(),
            [&](auto a, auto b) { return score(a, k) < score(b, k); });
        REQUIRE(winners[k].second == *oracle && *oracle == winner1);
    }
    REQUIRE(ve::Ds41PrefillSafetyTest::run(*engine, *be, why) == 0);
    if (shard) {
        REQUIRE(!be->evidence.epochs.empty());
        for (const auto& events : be->evidence.epochs) {
            REQUIRE(events.size() == 11);
            for (size_t j=0; j<events.size(); ++j) {
                REQUIRE(events[j][0] == (j >= 6) && events[j][3] && events[j][2] <= 40);
                if (j && j != 6) REQUIRE(events[j][1] == events[j-1][1] + 1);
            }
        }
    }

    // Nonzero dyadic head fixture: a compact synthetic Q8 block and FP32
    // Markov row per global vocab ID. Evaluate a scalar global chain and a
    // packed TP chain using the bound row order (including the real shortlist).
    // The setup fixture does not instantiate 40L weights or run device math.
    const auto qw = [](uint32_t id, unsigned c) { return int((id ^ (id >> (c % 11))) % 31u) - 15; };
    const auto xq = [](unsigned k, unsigned c) { return int((3*c + k*11) % 31) - 15; };
    const auto embed = [](int32_t id, unsigned c) { return float(((uint32_t(id) >> (c % 16)) & 3u)) * 0.125f; };
    const auto coeff = [](uint32_t id, unsigned c) { return float(int((id >> (c % 17)) % 13u) - 6) * 0.0625f; };
    const auto eval = [&](int32_t anchor, bool striped, ve::ProposalEvidence& res) {
        for (unsigned k = 0; k < engine->replicas()[0]->st[0].dspark_ids.size(); ++k) {
            std::pair<float, uint32_t> best{-INFINITY, UINT32_MAX};
            const auto fold = [&](const std::vector<uint32_t>& ids) {
                std::pair<float, uint32_t> local{-INFINITY, UINT32_MAX};
                for (uint32_t id : ids) {
                    int dot = 0;
                    float bias = 0;
                    if (striped) {
                        for (unsigned b = 0; b < 32; b += 4) {
                            int part = 0;
                            for (unsigned c = b; c < b + 4; ++c) part += qw(id, c) * xq(k, c);
                            dot += part;
                            for (unsigned c = b; c < b + 4; ++c) bias = std::fma(embed(anchor, c), coeff(id, c), bias);
                        }
                    } else for (unsigned c = 0; c < 32; ++c) {
                        dot += qw(id, c) * xq(k, c);
                        bias += embed(anchor, c) * coeff(id, c);
                    }
                    const float total = float(dot) * 0.001953125f + bias;
                    if (total > local.first || (total == local.first && id < local.second)) local = {total, id};
                }
                if (local.first > best.first || (local.first == best.first && local.second < best.second)) best = local;
            };
            if (striped) for (const auto& shard : bound_domains) fold(shard);
            else fold(domain);
            float hv = 0.f, me = 0.f;
            for (unsigned c = 0; c < 32; ++c) {
                hv = std::fma(float(xq(k, c)), 0.0009765625f, hv);
                me = std::fma(embed(anchor, c), float(c + 1) * 0.00390625f, me);
            }
            res.ids[k] = int32_t(best.second);
            res.confidence[k] = hv + me;
            anchor = res.ids[k];
        }
    };
    ve::ProposalEvidence scalar, wrong_anchor;
    eval(5103, false, scalar);
    eval(5103, true, be->evidence);
    eval(15255, true, wrong_anchor);
    REQUIRE(be->evidence.ids == scalar.ids &&
            !std::memcmp(be->evidence.confidence.data(),scalar.confidence.data(),sizeof(scalar.confidence)));
    if (full) {
        std::printf("TP3 synthetic head vs global oracle (ID:confidence bits):");
        for (size_t j=0; j<scalar.ids.size(); ++j) {
            uint32_t bits;
            std::memcpy(&bits,&be->evidence.confidence[j],sizeof bits);
            std::printf(" %d:%08x",be->evidence.ids[j],bits);
        }
        std::puts("");
    }
    REQUIRE(wrong_anchor.ids != scalar.ids || wrong_anchor.confidence != scalar.confidence);
    if (reference) {
        if (!straight) *reference = be->evidence;
        else {
            REQUIRE(be->evidence.ids == reference->ids && be->evidence.confidence == reference->confidence);
            REQUIRE(!be->evidence.epochs.empty());
            if (!ultra) REQUIRE(be->evidence.epochs == reference->epochs);
            else {
                REQUIRE(be->evidence.epochs.size() == reference->epochs.size());
                for (const auto& events : be->evidence.epochs) {
                    REQUIRE(events.size() == 6);
                    for (unsigned j=0; j<6; ++j) {
                        REQUIRE(events[j][0] == j/3 && events[j][3]);
                        if (j%3) REQUIRE(events[j][1] == events[j-1][1]+1);
                    }
                }
            }
        }
    }
    REQUIRE(ve::Ds41PrefillSafetyTest::dyn_depth(*engine, *be, why) == 0);
    return 0;
}

// Production Q4 32K compact-head binding audit (the pack's output.weight is VJ_Q4_DOT8 while the VM opcode stays
// GemvQ8Dp4a from the Q8 dense template; head_w4=true selects vj_dspark_tile_w4a4_v3). Verify that every rank
// emits the W4A4 tile with only its own balanced stripe rows (10944/10944/10880) and the compact scale plane —
// never a Rank-0 solo 32768-row cold path. The Q8 twin keeps the same per-rank rows.
static int test_q4_compact_head_binding() {
    std::string why;
    namespace ds = vjdsparkstraight;
    const uint32_t stripe[3] = {10944u, 10944u, 10880u};
    const uint32_t cols = 5120u;
    for (bool q4 : {true, false}) {
        for (uint32_t r = 0; r < 3u; ++r) {
            const uint32_t rows = stripe[r];
            const uint64_t va = 0x10000000ull + r * 0x1000000ull;
            const uint64_t codes = uint64_t(rows) * (q4 ? cols / 2u : cols);
            const uint64_t scales = uint64_t(rows) * (cols / 32u) * 2u;
            const uint64_t scale_va = va + codes;
            std::array<vm::VjVmOpDesc, 5> ops{};
            for (auto& d : ops) {
                d.opcode = vm::GemvQ8Dp4a;  // production template opcode; head_w4 selects the Q4 tile
                d.ptr0 = va; d.ptr1 = scale_va;
                d.ptr2 = 0x2000ull; d.ptr3 = 0x3000ull; d.ptr4 = 0x4000ull;
                d.rows = rows; d.cols = cols;
            }
            const auto op = [&](size_t i) -> const vm::VjVmOpDesc& { return ops[i]; };
            const auto planes = [&](size_t j, uint64_t c, uint64_t s) -> uint64_t {
                if (j != 0u || c != codes || s != scales * (q4 ? 1u : 1u)) return 0;
                // pack() passes scale bytes: rows * (cols/16) for both W4 and Q8 (cols/16 == (cols/32)*2).
                if (c != codes) return 0;
                return scale_va == va + c ? scale_va : 0ull;
            };
            const auto rb = [&](size_t, size_t k) -> uint64_t {
                return k ? uint64_t(cols / 32u) * (q4 ? 8u : 4u) : uint64_t(q4 ? cols / 2u : cols);
            };
            const auto wb = [&](size_t, size_t) -> uint64_t { return 4ull * rows; };
            std::string symbol;
            std::vector<uint8_t> packed;
            uint32_t groups = 0;
            const auto emit = [&](const char* sym, const auto& a, uint32_t g) {
                symbol = sym;
                packed.resize(sizeof(a));
                std::memcpy(packed.data(), &a, sizeof(a));
                groups = g;
                return true;
            };
            const auto fail = [&](const std::string& m) {
                why = m;
                return false;
            };
            REQUIRE(vmengine::dsparkbind::pack(
                ds::Dense, 5u, op, planes,
                [](uint64_t) -> const vm::VjExpertGemvDesc* { return nullptr; },
                rb, wb, emit, fail, /*fast=*/true, /*ffn_q8=*/true, 240u, 5120u, 0x5000ull, /*uploaded=*/true,
                /*ultra_v2=*/false, /*markov_format=*/0u, /*ultra_v3=*/true, /*head_w4=*/q4));
            ds::DenseArgs a{};
            REQUIRE(packed.size() == sizeof a);
            std::memcpy(&a, packed.data(), sizeof a);
            if (q4) {
                REQUIRE(symbol == "vj_dspark_tile_w4a4_v3" && a.format == ds::W4A4);
                REQUIRE(a.w == va && a.ws == scale_va);
            } else {
                REQUIRE(symbol == "vj_dspark_tile_q8_ffn" && a.format == ds::Q8Ffn);
                REQUIRE(a.w == va && a.ws == scale_va);
            }
            REQUIRE(a.rows == rows && a.cols == cols && a.m == 5u);
            REQUIRE(a.rows != 32768u);  // every rank owns only its balanced stripe
            REQUIRE(groups == (rows + 7u) / 8u);
        }
    }
    std::printf("DSpark Q4 compact head binding: 3-way stripes 10944/10944/10880, tile_w4a4_v3 per rank (no Rank-0 solo head)\n");
    return 0;
}

int main(int argc, char** argv) {
    if (test_q4_compact_head_binding() != 0) return 1;
    if (argc == 3 && (std::strcmp(argv[1], "--shard-v3") == 0 || std::strcmp(argv[1],"--full-v3")==0))
        return run(true, argv[2], true, nullptr, true, argv[1]);
    if (argc == 3 && (std::strcmp(argv[1], "--ultra-v2") == 0 || std::strcmp(argv[1], "--ultra-v3") == 0)) {
        std::string why;
        const bool is_v3 = std::strcmp(argv[1], "--ultra-v3") == 0;
        const auto toggles = is_v3
            ? ds41_toggles_from_env([](const char* key) -> const char* {
                  return std::strcmp(key, "VJ_DS41_DSPARK_ULTRA_V3") == 0 ? "1" : nullptr;
              })
            : ds41_toggles_from_env([](const char* key) -> const char* {
                  return std::strcmp(key, "VJ_DS41_DSPARK_ULTRA_V2") == 0 ? "1" : nullptr;
              });
        REQUIRE((is_v3 ? toggles.dspark_ultra_v3 : toggles.dspark_ultra_v2) &&
                toggles.dspark_ultra_draft && toggles.dspark_straight);
        for (const char* path : std::array<const char*, 2>{nullptr, argv[2]}) {
            ve::ProposalEvidence ref;
            REQUIRE(!run(true, path, false, &ref));
            REQUIRE(!run(true, path, true, &ref, true));
            REQUIRE(!run(true, path, true, &ref, true, argv[1]));
        }
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--dloop") == 0) {
        using namespace dsparkdloop;
        std::string why;
        setenv("VJ_DS41_DSPARK_DLOOP", "1", 1);
        REQUIRE(config(6).stages == 2 && config(4).stages == 0 && config(6).logp_min == -0.35);
        const double lp[]{std::log(0.9), std::log(0.88), std::log(0.98)};
        const double sum = lp[0] + lp[1] + lp[2];
        REQUIRE(gate(lp, 3, sum) && !gate(lp, 3, std::nextafter(sum, 0.)) && !gate(lp, 2, sum));
        const double invalid[]{0, NAN, 0};
        REQUIRE(!gate(invalid, 3, -100));
        LogProbability p;
        p.add(998.f, 1.f); p.add(1000.f, 0.f);
        REQUIRE(std::abs(p.argmax_logp() + std::log1p(std::exp(-1.))) < 1e-14);
        return run(true, argv[2], true, nullptr, true, argv[1]);
    }
    if (argc == 3 && std::strcmp(argv[1], "--recovery-linear") == 0) {
        std::string why;
        // Use the real generate/verify/commit entry, never fake elapsed host timings here.
        // Recovery activation and backoff with controlled clocks are tested in test_spec_cascade.
        setenv("VJ_DS41_VERIFY_TREE", "0", 1);
        setenv("VEGAJET_SPEC_CASCADE", "0", 1);
        setenv("VEGAJET_PREFIX_CACHE", "0", 1);
        setenv("VJ_DS41_ROUND_POLICY_V2", "0", 1);
        setenv("VJ_DS41_DSPARK_SMART_EXIT", "1", 1);
        setenv("VJ_DS41_SMART_EXIT_V2", "1", 1);
        setenv("VJ_DS41_DEPTH_GOV", "1", 1);
        setenv("VJ_DS41_VERIFY_M1_K0", "1", 1);
        setenv("VJ_DS41_DEPTH_GOV_RAW_STEP", "0", 1);
        setenv("VJ_DS41_DEPTH_GOV_FIXED_COST", "0", 1);
        std::vector<int32_t> control, trial;
        setenv("VJ_DS41_DEPTH_GOV_RECOVERY", "0", 1);
        REQUIRE(!run(true, argv[2], true, nullptr, true, "--tree-off", &control));
        setenv("VJ_DS41_DEPTH_GOV_RECOVERY", "1", 1);
        REQUIRE(!run(true, argv[2], true, nullptr, true, "--tree-off", &trial));
        REQUIRE(trial == control && trial.size() == size_t(ve::kTreeTokens) && trial.front() == 5103);
        for (size_t j = 1; j < trial.size(); ++j) REQUIRE(trial[j] == ve::DsparkMock::truth(uint32_t(j + 1)));
        std::printf("Recovery mock: %zu token IDs identical (off == on == greedy oracle)\n", trial.size());
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--smart-v2") == 0) {
        std::string why;
        std::vector<int32_t> baseline, trial;
        setenv("VJ_DS41_VERIFY_TREE", "0", 1);
        setenv("VEGAJET_SPEC_CASCADE", "0", 1);
        setenv("VEGAJET_PREFIX_CACHE", "0", 1);
        setenv("VJ_DS41_DSPARK_SMART_EXIT", "1", 1);
        setenv("VJ_DS41_DEPTH_GOV", "1", 1);
        setenv("VJ_DS41_DEPTH_GOV_FIXED_COST", "1", 1);
        unsigned before = 0, after = 0;
        setenv("VJ_DS41_SMART_EXIT_V2", "0", 1);
        REQUIRE(!run(true, argv[2], true, nullptr, true, "--tree-off", &baseline, &before));
        setenv("VJ_DS41_SMART_EXIT_V2", "1", 1);
        REQUIRE(!run(true, argv[2], true, nullptr, true, "--tree-off", &trial, &after));
        REQUIRE(after > before); // exercise backoff, not just equivalence with a disabled flag
        REQUIRE(trial == baseline && trial.size() == size_t(ve::kTreeTokens) && trial.front() == 5103);
        for (size_t j = 1; j < trial.size(); ++j) REQUIRE(trial[j] == ve::DsparkMock::truth(uint32_t(j + 1)));
        std::printf("Smart exit: %zu token IDs bit-identical (V1 == V2 == oracle)\n", trial.size());
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--round-v2") == 0) {
        // Reuse the linear target oracle (including first-row and interior
        // rejections) across a ring wrap. A second confidence cut would force
        // every verify to M=2 and trip the oracle's linear-pass assertion.
        std::string why;
        std::vector<int32_t> stream;
        setenv("VJ_DS41_VERIFY_TREE", "0", 1);
        setenv("VEGAJET_PREFIX_CACHE", "0", 1);
        setenv("VJ_DS41_ROUND_POLICY_V2", "1", 1);
        setenv("VJ_DS41_DEPTH_GOV_FIXED_COST", "1", 1);
        setenv("VEGAJET_DSPARK_P_MIN", "1", 1);
        setenv("VJ_DS41_DSPARK_K_MIN", "1", 1);
        setenv("VJ_SPEC_PROF", "1", 1);
        REQUIRE(!run(true, argv[2], true, nullptr, true, "--tree-round-v2", &stream));
        REQUIRE(stream.size() == size_t(ve::kTreeTokens) && stream.front() == 5103);
        for (size_t j = 1; j < stream.size(); ++j) REQUIRE(stream[j] == ve::DsparkMock::truth(uint32_t(j + 1)));
        std::printf("V2 linear verify: %zu token IDs bit-identical to target oracle\n", stream.size());
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--tree") == 0) {
        // W88 end-to-end parity: the same oracle target, linear verify (VJ_DS41_VERIFY_TREE=0, engine bound
        // without any tree state) vs the M=6 top-2 tree (=1). Lossless = the emitted streams are identical.
        std::string why;
        std::vector<int32_t> linear, tree;
        // Force warm replay through position changes unless explicitly testing the uncached path.
        for (const char* flag : {"VJ_DS41_VERIFY_HOST_ZERO", "VJ_DS41_VERIFY_COMPACT_SEED", "VJ_DS41_VERIFY_MOE_PREP_FUSE"})
            setenv(flag, "1", 0);
        setenv("VEGAJET_PREFIX_CACHE_SPILL", "0", 1);
        unsetenv("VJ_DS41_PROSE_ADAPTIVE_TREE");
        unsetenv("VJ_DS41_PROSE_ROOT_RESCUE");
        setenv("VEGAJET_SPEC_CASCADE", "0", 1);
        setenv("VJ_DS41_VERIFY_TREE", "0", 1);
        REQUIRE(!run(true, argv[2], true, nullptr, true, "--tree-off", &linear));
        setenv("VJ_DS41_VERIFY_TREE", "1", 1);
        REQUIRE(!run(true, argv[2], true, nullptr, true, "--tree", &tree));
        unsetenv("VJ_DS41_VERIFY_TREE");
        setenv("VJ_DS41_PROSE_ADAPTIVE_TREE", "1", 1);
        setenv("VEGAJET_SPEC_CASCADE", "1", 1);
        setenv("VJ_DS41_VERIFY_ZERO_HOST", "1", 1);
        setenv("VJ_DS41_DEPTH_GOV", "1", 1);
        setenv("VJ_DS41_DSPARK_SMART_EXIT", "1", 1);
        std::vector<int32_t> adaptive;
        REQUIRE(!run(true, argv[2], true, nullptr, true, "--tree", &adaptive));
        REQUIRE(linear == adaptive);
        unsetenv("VJ_DS41_PROSE_ADAPTIVE_TREE");
        setenv("VJ_DS41_PROSE_ROOT_RESCUE", "1", 1);
        setenv("VEGAJET_SPEC_CASCADE", "0", 1);
        setenv("VJ_DS41_DEPTH_GOV_FIXED_COST", "1", 1);
        setenv("VJ_DS41_VERIFY_M1_K0", "0", 1);
        std::vector<int32_t> rescue;
        REQUIRE(!run(true, argv[2], true, nullptr, true, "--tree", &rescue));
        REQUIRE(linear == rescue);
        REQUIRE(linear.size() == size_t(ve::kTreeTokens) && linear == tree && linear.front() == 5103);
        for (size_t j = 1; j < linear.size(); ++j) REQUIRE(linear[j] == ve::DsparkMock::truth(uint32_t(j + 1)));
        std::printf("W88 tree e2e parity: %zu tokens bit-identical (linear == tree == adaptive == rescue == oracle)\n", linear.size());
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--mri") == 0) {
        setenv("VJ_DS41_DSPARK_MRI", "1", 1);
        return run(true, argv[2], true, nullptr, true, argv[1]);
    }
    ve::ProposalEvidence reference;
    const char* shortlist = argc > 1 ? argv[1] : nullptr;
    const auto gv = [](const char* name) -> const char* {
        return std::strcmp(name, "VJ_DS41_DSPARK_ULTRA_DRAFT") == 0 ? "1" : nullptr;
    };
    const auto toggles = ds41_toggles_from_env(gv);
    if (!toggles.dspark_ultra_draft || !toggles.dspark_straight) return 1;
    return (!shortlist && run(false)) || run(true, shortlist, false, &reference) ||
           run(true, shortlist, true, &reference) || run(true, shortlist, true, &reference, true);
}
