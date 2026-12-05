// SPDX-License-Identifier: AGPL-3.0-only
#include "core/engram_hash.hpp"

namespace vegajet::engram {

void hash_token(const blueprint::EngramHash& h, uint32_t e, uint32_t n_gram, uint32_t n_head, int32_t token, int64_t pos,
                const int32_t* history, uint32_t n_history, std::vector<int32_t>* ids, std::vector<float>* valid) {
    constexpr int64_t kDead = -1;
    const uint32_t n_cols = (n_gram - 1) * n_head;
    const uint64_t* mult = h.mult.data() + size_t(e) * n_gram;
    const uint32_t* primes = h.primes.data() + size_t(e) * n_cols;
    const uint32_t* offs = h.offsets.data() + size_t(e) * n_cols;
    const int64_t pad = h.token_map[h.pad_id];
    const auto cid = [&](int32_t t) -> int64_t {
        return t < 0 || t >= static_cast<int32_t>(h.token_map.size()) ? kDead : h.token_map[size_t(t)];
    };
    ids->assign(n_cols, 0);
    valid->assign(n_cols, 0.0f);
    std::vector<uint64_t> toks(n_gram);
    int64_t c = cid(token);
    const bool dead = c == kDead;
    toks[0] = static_cast<uint64_t>(dead ? pad : c);
    for (uint32_t s = 1; s < n_gram; ++s) {
        c = pos - int64_t(s) < 0 || s > n_history ? kDead : cid(history[s - 1]);
        toks[s] = static_cast<uint64_t>(c == kDead ? pad : c);
    }
    uint64_t rolling = toks[0] * mult[0];
    for (uint32_t o = 1; o < n_gram; ++o) {
        rolling ^= toks[o] * mult[o];
        for (uint32_t hh = 0; hh < n_head; ++hh) {
            const uint32_t col = (o - 1) * n_head + hh;
            (*ids)[col] = static_cast<int32_t>(rolling % primes[col] + offs[col]);
            (*valid)[col] = dead ? 0.0f : 1.0f;
        }
    }
}

}  // namespace vegajet::engram
