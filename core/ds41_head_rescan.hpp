// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <limits>
#include "core/certified_head_rescan.hpp"
#include "core/vm_engine.hpp"
#include "ops/kernels/vj_ds41_head_rescore_list.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"

namespace vegajet::vmengine {

// Request-local under owner.mu. Bind the actual target view (including dual
// raw), not the draft, a verify projection, or the nominal logits sink.
class ScalarHeadRescan {
    using Head = vjds41spec::HeadArgs;
    using Pair = sampling::certified_head::Pair;
    using Shard = sampling::certified_head::Shard;
    struct Rank {
        Head head{};
        uint64_t kernel = 0;
        std::vector<uint32_t> part;
    };
    Backend& be_;
    Replica& r_;
    std::vector<Rank> ranks_;
    std::vector<Shard> shards_;
    Pair raw_;

    std::vector<float> evaluate(size_t t, const std::vector<uint32_t>& ids) {
        const auto rank = r_.ranks[t];
        const auto& local = ranks_[t];
        const auto& h = local.head;
        constexpr size_t limit = vjds41list::kLimit;
        auto& scratch = r_.st[t].head_rescan_scratch;
        if (!scratch) scratch = be_.arena(rank).alloc(8 * limit, 256, kfd::Tier::HOT);
        if (!scratch) throw std::runtime_error("head rescan: no list scratch");
        std::vector<float> scores(ids.size(), std::numeric_limits<float>::quiet_NaN());
        std::string why;
        for (size_t base = 0; base < ids.size(); base += limit) {
            const auto n = static_cast<uint32_t>(std::min(limit, ids.size() - base));
            const vjds41list::Args a{h.x, h.gamma, h.w, h.ws, scratch, scratch + 4 * limit,
                                     h.rows, h.dim, n, h.eps};
            // Poison every output, including reused chunks: an unwritten score
            // must fail the certificate, never inherit an earlier finite logit.
            const Backend::UploadRange inputs[] = {{a.cand_ids, ids.data() + base, n * 4u},
                                                   {a.out_scores, scores.data() + base, n * 4u}};
            BatchDispatch d{};
            d.kernel_object = local.kernel;
            d.grid_x = 256u * ((n + 7u) / 8u);
            d.wg_x = 256;
            d.kernarg_bytes = sizeof a;
            std::memcpy(d.kernarg, &a, sizeof a);
            // rescan calls us once per nonempty shard and needs the results
            // synchronously. Never leave a submitted rank live on return.
            if (!be_.upload_ranges(rank, inputs, 2, &why) ||
                !be_.submit_batch_dispatches(rank, {d}, 1, &why) || !be_.wait(rank, &why) ||
                !be_.download(rank, scores.data() + base, a.out_scores, n * 4u, &why))
                throw std::runtime_error("head rescan rank " + std::to_string(rank) + ": " + why);
        }
        return scores;
    }

public:
    ScalarHeadRescan(Backend& be, Replica& r, const vmplan::TokenPlan& plan, uint64_t vocab)
        : be_(be), r_(r), ranks_(r.ranks.size()) {
        if (r.head_rescan || ranks_.empty() || ranks_.size() > 4 || r.st.size() != ranks_.size())
            throw std::invalid_argument("head rescan: invalid replica");
        size_t target = SIZE_MAX;
        for (size_t i = 0; i < plan.launches.size(); ++i) {
            const auto& l = plan.launches[i];
            if (l.layer >= 0) continue;
            if (l.tag == vmds41::kTagHeadScreen || (l.tag == vmds41::kTagHead &&
                (target != SIZE_MAX || l.kernel != vmplan::Kernel::Ds41Head || l.attrs.count("head_q2_screen"))))
                throw std::invalid_argument("head rescan: requires one unscreened Q4 target");
            if (l.tag == vmds41::kTagHead) target = i;
        }
        uint64_t covered = 0;
        for (size_t t = 0; t < ranks_.size(); ++t) {
            const auto& s = r.st[t];
            const auto it = std::find_if(s.standalone.begin(), s.standalone.end(), [&](const auto& d) {
                return d.launch == target && d.symbol == vjds41spec::kHeadSymbol;
            });
            const size_t index = it - s.standalone.begin();
            if (target == SIZE_MAX || it == s.standalone.end() || !s.standalone_args ||
                index >= s.standalone_args->size() || (*s.standalone_args)[index].size() != sizeof(Head))
                throw std::invalid_argument("head rescan: missing scalar descriptor");
            auto& local = ranks_[t];
            auto& h = local.head;
            std::memcpy(&h, (*s.standalone_args)[index].data(), sizeof h);
            const auto groups = std::min(360u, (h.rows + 7u) / 8u);
            // pack_head validated x/gamma and allocated exactly 8 B/group.
            // The list kernel additionally requires dim=5120 and signed SRD spans.
            const auto w = std::find_if(s.weights.begin(), s.weights.end(), [&](const auto& v) { return v.va == h.w; });
            if (!s.io || !s.has_device_argmax || (ranks_.size() > 1 && (!s.head_sharded || !s.has_device_tropical_argmax)) ||
                h.tp_n != ranks_.size() || h.me != t || !h.epoch || h.row0 != covered || h.row0 != s.head_row0 ||
                !h.rows || h.rows != s.logits_n || h.dim != vjds41list::kDim || h.rows > 0x7fffffffu / (h.dim / 2) ||
                !h.x || h.x % 4 || h.gamma % 4 || !h.part || h.part % 8 || !h.w || h.w % 16 || !h.ws ||
                h.ws != h.w + uint64_t(h.rows) * (h.dim / 2) || !std::isfinite(h.eps) || h.eps <= 0 ||
                w == s.weights.end() || w->genesis_w4 != 1 || w->scale_va != h.ws ||
                w->rows != h.rows || w->cols != h.dim || w->row0 != h.row0 ||
                w->bytes < uint64_t(h.rows) * (h.dim / 2 + h.dim / 16) ||
                h.out_next != s.io + offsetof(IoBlock, next) || h.status != s.io + offsetof(IoBlock, status) ||
                it->wg_x != 256 || it->grid_x != 256 * groups || it->grid_y != 1)
                throw std::invalid_argument("head rescan: incompatible scalar head");
            local.part.resize(groups * 2);
            covered += h.rows;
            std::string why;
            if (!be.kernel(r.ranks[t], vjds41list::kListSymbol, &local.kernel, &why) || !local.kernel)
                throw std::runtime_error("head rescan: list kernel unavailable: " + why);
        }
        if (covered != vocab) throw std::invalid_argument("head rescan: incomplete vocabulary");
        r.head_rescan = this;
    }
    ScalarHeadRescan(const ScalarHeadRescan&) = delete;
    ~ScalarHeadRescan() { r_.head_rescan = nullptr; }

    void capture(const IoBlock& io) {
        raw_.id = static_cast<uint32_t>(io.next);
        std::memcpy(&raw_.value, &io.reserved[11], sizeof(float));
        shards_.clear();
    }

    Pair select(const sampling::PresenceWindow& history, float penalty, int32_t banned) {
        if (shards_.empty()) {
            std::array<Backend::DownloadRequest, 4> requests{};
            for (size_t t = 0; t < ranks_.size(); ++t) {
                auto& local = ranks_[t];
                requests[t] = {r_.ranks[t], local.part.data(), local.head.part, local.part.size() * 4};
            }
            std::string why;
            if (!be_.download_many(requests.data(), ranks_.size(), &why))
                throw std::runtime_error("head partial download: " + why);
            for (const auto& local : ranks_)
                shards_.push_back(Shard::scalar(local.head.row0, local.head.rows, local.part.data(), local.part.size() * 4));
        }
        sampling::certified_head::Rules rules;
        rules.presence = penalty;
        if (banned >= 0) rules.banned.insert(static_cast<uint32_t>(banned));
        return sampling::certified_head::rescan(raw_, shards_, history, rules,
            [&](size_t t, const auto& ids) { return evaluate(t, ids); }).winner;
    }
};
} // namespace vegajet::vmengine
