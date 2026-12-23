// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include "ops/kernels/q4/q4_abi.hpp"

namespace vegajet::q4 {
// Single-sequence speculation. The embedding for draft input i is also
// trunk input i. Its PLE pages have already been requested by the caller.
// Save both while the draft runs; the last prediction has no draft launch.
struct DraftInputs {
    using Rows = std::array<uint32_t, 16>;
    std::vector<int32_t> ids;
    std::vector<Rows> rows;
    std::vector<float> tok, ple;

    void clear() { ids.clear(); rows.clear(); tok.clear(); ple.clear(); }
    void requested(int32_t id, const Rows& key) {
        if (ids.size() >= kQ4MaxCheck) clear();
        ids.push_back(id);
        rows.push_back(key);
    }
    // Only the first n inputs go into the check: the last draft was not worth its row.
    void trim(size_t n) {
        if (!n || n >= ids.size() || tok.size() != (ids.size()-1)*kD) return;
        ids.resize(n), rows.resize(n), tok.resize((n-1)*kD), ple.resize((n-1)*kD);
    }
    template<class Host>
    void stage(const Host& host, int32_t id, const float* embedding) {
        if (ids.empty() || ids.back() != id || tok.size() != (ids.size()-1)*kD) return;
        tok.insert(tok.end(), embedding, embedding+kD);
        ple.resize(tok.size());
        host.read_ple(rows.back(), ple.data()+ple.size()-kD);
    }
    template<class Host>
    bool reuse(const Host& host, const std::vector<int32_t>& check_ids, const std::vector<Rows>& check_rows,
               std::vector<float>& check_tok, std::vector<float>& check_ple) {
        // A shorter speculative round, rollback, or changed history may
        // invalidate even identical token IDs. Never reuse on a partial key.
        if (ids.empty() || ids != check_ids || rows != check_rows || tok.size()+kD != ids.size()*kD) return false;
        stage_last(host);
        check_tok.swap(tok);
        check_ple.swap(ple);
        clear();
        return true;
    }
private:
    template<class Host>
    void stage_last(const Host& host) {
        tok.resize(ids.size()*kD);
        ple.resize(tok.size());
        host.lookup_tok_embd(ids.back(), tok.data()+tok.size()-kD);
        host.read_ple(rows.back(), ple.data()+ple.size()-kD);
    }
};
} // namespace vegajet::q4
