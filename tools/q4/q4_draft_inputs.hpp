// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include "ops/kernels/q4/q4_abi.hpp"
#include "tools/q4/q4_host_pool.hpp"

namespace vegajet::q4 {
// Verification inputs. For one chat, save embedding and PLE rows during
// drafting; the final prediction has no draft launch. For wide checks,
// optionally decode the resident table directly into the current batch.
struct DraftInputs {
    using Rows = std::array<uint32_t, 16>;
    std::vector<int32_t> ids;
    std::vector<Rows> rows;
    std::vector<float> tok, ple;

    // A wide check may read a resident table directly without per-page hints.
    // Use the keys computed by gather after any joins, rollbacks or trimming.
    HostPool* helpers = nullptr;
    bool direct = false;
    void clear() {
        ids.clear(); rows.clear(); tok.clear(); ple.clear();
        helpers = nullptr; direct = false;
    }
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
        if (direct && check_ids.size() > kQ4MaxCheck && check_rows.size() == check_ids.size()) {
            const size_t n = check_ids.size();
            check_tok.resize(n*kD);
            check_ple.resize(n*kD);
            const uint32_t parts = helpers ? std::min(uint32_t(n), helpers->size()+1u) : 1;
            auto read = [&](uint32_t part) {
                for (size_t i = n*part/parts; i < n*(part+1)/parts; ++i) {
                    host.lookup_tok_embd(check_ids[i], check_tok.data()+i*kD);
                    host.read_ple(check_rows[i], check_ple.data()+i*kD);
                }
            };
            if (parts > 1) helpers->run(parts, read); else read(0);
            clear();
            return true;
        }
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
