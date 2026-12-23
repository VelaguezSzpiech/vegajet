// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
namespace vegajet::b6 {
// Anchor position = length of committed prefix, not its last row index.
// Selected rows are from anchor-1 for W11 paired layers 28,32,36. Source
// layer 20 has ratio 1. Keys and valid are scratch [3][640][512 or 1].
struct Context {
    uint64_t latent,pick[3],window[3],keys,valid;
    uint32_t pos,pad;
    bool ready() const {
        if (!pos || pos>=1048576 || !latent || !keys || !valid || (keys|valid)%4) return false;
        for (int i=0;i<3;i++) if (!window[i] || (pos>512 && (!pick[i] || pick[i]%4))) return false;
        return true;
    }
};
static_assert(sizeof(Context)==80);
} // namespace vegajet::b6
