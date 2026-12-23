// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include <cstdlib>
#include <cstring>

namespace fitq_verify {
struct Policy {
    U kmin=0, protect=3;
    bool active(int layer, U layers) const {
        return kmin && kmin<slots && layer>=0 && U(layer)>=protect &&
               U(layer)<layers && layers-U(layer)>protect;
    }
};
inline Policy read_policy() {
    auto on=[](const char* key) {
        const char* s=std::getenv(key);
        return s && !std::strcmp(s,"1");
    };
    // ACCEPTMOE is an alias for this causal policy, not Q3 entropy sizing.
    if (!on("VJ_DS41_FITQ_COPRUNE") && !on("VJ_DS41_FITQ_ACCEPTMOE")) return {};
    auto number=[](const char* key, U fallback, U lo, U hi) {
        const char* s=std::getenv(key);
        if (!s || *s<'0' || *s>'9') return fallback;
        char* end=nullptr;
        auto n=std::strtoul(s,&end,10);
        return !*end && n>=lo && n<=hi ? U(n) : fallback;
    };
    return {number("VJ_DS41_FITQ_COPRUNE_KMIN",2,1,slots),
            number("VJ_DS41_FITQ_COPRUNE_PROTECT",3,0,40)};
}
// Binding, prewarm and replay must see the same settings on every rank.
inline Policy policy() {
    static const Policy config=read_policy();
    return config;
}
}
