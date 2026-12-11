// SPDX-License-Identifier: AGPL-3.0-only
#include "core/warm_checkpoint.hpp"
using namespace vegajet::vmengine;

int main() {
    struct Device : MockBackend {
        Device() : MockBackend(1, 4096, {}) {}
        int resets = 0;
        bool reset_peer_state() override { ++resets; return true; }
    } be;
    Replica r;
    r.ranks = {0};
    r.st.resize(1);
    auto& a = be.arena(0);
    const auto va = a.alloc(12, 4);
    WeightRec w;
    w.va = va + 4;
    w.bytes = 4;
    r.st[0].weights.push_back(w);
    std::string why;
    uint32_t values[] = {7, 42, 9};
    if (!be.upload(0, va, values, sizeof(values), &why)) return 1;
    WarmCheckpoint checkpoint;
    if (!checkpoint.capture(be, r, &why)) return 2;
    for (int i = 0; i < 2; ++i) {
        r.st[0].epoch = 87;
        r.st[0].bar_primed = true;
        r.history.push_back(1);
        uint32_t dirty[] = {999, 43, 777};
        if (!be.upload(0, va, dirty, sizeof(dirty), &why) || !checkpoint.restore(be, r, &why)) return 3;
        if (!be.read(0, va, values, sizeof(values)) || values[0] != 7 || values[1] != 43 || values[2] != 9) return 4;
        if (r.st[0].epoch || r.st[0].bar_primed || !r.history.empty() || be.resets != i + 1) return 5;
    }
    a.alloc(4, 4);
    if (checkpoint.restore(be, r, &why)) return 6;
    a.quarantine.emplace_back(0, 4);
    if (WarmCheckpoint().capture(be, r, &why)) return 7;
    return 0;
}
