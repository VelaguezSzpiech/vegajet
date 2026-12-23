// SPDX-License-Identifier: AGPL-3.0-only
// One chat with the draft layer: drafts, check and rollback for the decode loops.
#pragma once
#include <span>
#include <vector>

#include "tools/q4/q4_cache.hpp"

namespace vegajet::q4 {

// Speculative MTP backend implementing vegajet::m5n::spec_decode contract with:
//   - Zero-copy in-register GDN pending replay + snapshot Conv1d/PLE rollback
//   - Fused MTP KV refresh + depth-1 draft in ONE launch (100% exact MTP KV cache!)
struct Q4MtpBackend {
    Q4Instance& eng;
    uint32_t sid = 0;
    uint32_t cur_pos = 0;
    uint32_t last_verify_len = 0;
    std::vector<int32_t> last_verify_in{};
    // Pending accepted tokens from previous verify awaiting MTP KV refresh (batched into next depth-0 draft!)
    uint32_t prev_base_pos = 0;
    std::vector<int32_t> prev_accepted_toks;
    bool depth0_flushed = false;
    bool h_in_res = false;     // hidden rows of the last verify still sit in res_hc (else: mtp_h_saved, after prefill)
    uint32_t draft_row = 0;    // row of res_hc that holds the last draft's hidden state
    PrefixCache* cache = nullptr;  // null: compute every prompt from the start

    int32_t prefill(const std::vector<int32_t>& prompt, uint32_t chunk) {
        PrefixCache none(eng, 0);
        prev_accepted_toks.clear();
        depth0_flushed = false;
        h_in_res = false;
        draft_row = 0;
        const int32_t first = (cache ? *cache : none).prefill(sid, prompt, chunk, true);
        cur_pos = uint32_t(prompt.size());
        prev_base_pos = cur_pos - 1u;
        return first;
    }

    int planned = 0;  // drafts of this round, 0 = unknown
    void announce(int depth) {
        if (!planned) return;
        if (depth + 1 < planned) eng.expect = eng.draft_shape(1, cur_pos + uint32_t(depth), 2, depth == 0 ? uint32_t(prev_accepted_toks.size()) : 0u);
        else eng.expect = eng.verify_shape(uint32_t(depth) + 2u, cur_pos + uint32_t(depth) + 1u);
    }

    std::vector<int32_t> recent;  // the tokens before the next requested row
    void request_row(int32_t tok) {
        if (!eng.cfg.has_ple) return;
        const auto rows = eng.host.ple_rows(tok, recent);
        eng.host.request_ple(rows);
        if (eng.stage_inputs) eng.draft_inputs.requested(tok, rows);
        recent.push_back(tok);
    }

    // Adaptive rounds: before the drafts their likely number, after them the number that is checked.
    void expect_drafts(int k) {
        planned = k;
        eng.draft_inputs.trim(size_t(k) + 1u);
    }

    int32_t mtp_draft_one(int32_t tok, int depth, float& margin_out) {
        announce(depth);
        // The check needs the n-gram rows of the pending token and of every draft: request them as soon as the token is known.
        if (depth == 0) {
            eng.draft_inputs.clear();
            const auto& h = eng.seq_tok_hist[sid];
            recent.assign(h.end() - std::ptrdiff_t(std::min<size_t>(h.size(), 2u)), h.end());
            request_row(tok);
        }
        if (depth == 0) {
            std::vector<BatchToken> mbt;
            for (size_t i = 0; i < prev_accepted_toks.size(); ++i)
                mbt.push_back({sid, prev_base_pos + uint32_t(i), prev_accepted_toks[i]});
            mbt.push_back({sid, cur_pos - 1u, tok});
            BatchOut bo = eng.mtp_step_batch(mbt, false, nullptr, true, h_in_res ? 0 : 1);
            const uint32_t last = uint32_t(mbt.size() - 1u);
            draft_row = last;
            depth0_flushed = true;
            margin_out = bo.margin[last];
            request_row(int32_t(bo.tokens[last]));
            return int32_t(bo.tokens[last]);
        } else {
            BatchOut bo = eng.mtp_step_batch({{sid, cur_pos - 1u + uint32_t(depth), tok}}, false, nullptr, true, 2, draft_row);
            draft_row = 0;
            margin_out = bo.margin[0];
            request_row(int32_t(bo.tokens[0]));
            return int32_t(bo.tokens[0]);
        }
    }

    void mtp_draft(int32_t pending, int k, int32_t* out) {
        float m = 0.0f;
        int32_t cur = pending;
        planned = k;
        for (int d = 0; d < k; ++d) {
            cur = mtp_draft_one(cur, d, m);
            out[d] = cur;
        }
    }

    bool looked = false;  // the drafts of this round were copied from the text
    void lookup_draft(int32_t pending, std::span<const int32_t> drafts) {
        looked = true;
        planned = int(drafts.size());
        const auto& h = eng.seq_tok_hist[sid];
        recent.assign(h.end() - std::ptrdiff_t(std::min<size_t>(h.size(), 2u)), h.end());
        request_row(pending);
        for (int32_t t : drafts) request_row(t);
        eng.draft_inputs.clear();  // no draft runs that could prepare them
    }

    void verify(std::span<const int32_t> in, int32_t* argmax) {
        // If K=0 skipped mtp_draft, flush any pending accepted tokens + pending into MTP KV without LM head!
        if (!depth0_flushed && eng.cfg.has_mtp) {
            std::vector<BatchToken> mbt;
            for (size_t i = 0; i < prev_accepted_toks.size(); ++i)
                mbt.push_back({sid, prev_base_pos + uint32_t(i), prev_accepted_toks[i]});
            mbt.push_back({sid, cur_pos - 1u, in[0]});
            if (looked) eng.expect = eng.verify_shape(uint32_t(in.size()), cur_pos + uint32_t(in.size()) - 1u);
            eng.mtp_step_batch(mbt, false, nullptr, false, h_in_res ? 0 : 1);
            depth0_flushed = true;
        }
        const uint32_t n = uint32_t(in.size());
        std::vector<BatchToken> bt;
        bt.reserve(n);
        for (uint32_t i = 0; i < n; ++i) bt.push_back({sid, cur_pos + i, in[i]});
        if (planned && n == uint32_t(planned) + 1u)  // if all drafts hold, the next round starts the same way
            eng.expect = looked ? eng.refresh_shape(n, cur_pos + n - 1u) : eng.draft_shape(n, cur_pos + n - 1u, 0, 0);
        planned = 0;
        looked = false;
        BatchOut bo = eng.step_batch(bt, true, nullptr, true);
        h_in_res = true;
        for (uint32_t i = 0; i < n; ++i) argmax[i] = int32_t(bo.tokens[i]);
        last_verify_len = n;
        last_verify_in.assign(in.begin(), in.end());
    }

    void rollback(int keep) {
        eng.rollback_seq(sid, uint32_t(keep), last_verify_len, cur_pos);
        prev_base_pos = cur_pos;
        prev_accepted_toks.clear();
        for (int i = 1; i < keep; ++i) prev_accepted_toks.push_back(last_verify_in[size_t(i)]);
        cur_pos += uint32_t(keep);
        depth0_flushed = false;
    }
};

}  // namespace vegajet::q4
