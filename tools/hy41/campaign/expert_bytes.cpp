// SPDX-License-Identifier: AGPL-3.0-only
#include "core/hy41_layout.hpp"
#include <iostream>
int main() {
    using namespace vegajet::hy41;
    for (unsigned l=1; l<kLayers; ++l) {
        const auto gate=gate_fmt(l), up=up_fmt(l), down=down_fmt(l);
        std::cout << l << ' ' << gate << ' ' << up << ' ' << down << ' '
                  << expert_gate_stride(gate)+expert_gate_stride(up) << ' '
                  << expert_down_stride(down) << '\n';
    }
}
