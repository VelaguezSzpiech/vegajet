// SPDX-License-Identifier: AGPL-3.0-only
// Test bridge: decode one raw g64 payload with the engine, for bitwise comparison with NumPy.
#include "core/quant_repacker.hpp"
#include <cstdio>
#include <vector>

int main() {
    using namespace vegajet::quant;
    PackedVjSub4 p;
    p.format = NativeFormat::VJ_Q3_DOT8;
    p.group = 64;
    if (std::fread(&p.rows, 4, 1, stdin) != 1 || std::fread(&p.cols, 4, 1, stdin) != 1 ||
        !p.rows || !p.cols || p.cols % 64) return 1;
    const size_t count = size_t(p.rows) * p.cols;
    p.qs.resize(count / 32 * 3 + 4);
    p.dm.resize(count / 64);
    if (std::fread(p.qs.data(), 4, p.qs.size(), stdin) != p.qs.size() ||
        std::fread(p.dm.data(), 4, p.dm.size(), stdin) != p.dm.size() || std::getchar() != EOF) return 1;
    std::vector<float> out(count);
    dequantize_vj_sub4(p, out.data());
    return std::fwrite(out.data(), 4, count, stdout) == count ? 0 : 1;
}
