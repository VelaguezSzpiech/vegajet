// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only offline integration. Build with -ffunction-sections and --gc-sections
// (see NANO_RSLORA.md): exercise the real production loader without initializing HSA.
#include <iostream>
#define main vj_m5n_gpu_main
#include "tools/m5n/vj_m5n_engine.cpp"
#undef main
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    Loader l;
    l.open(argv[1]);
    if (l.adapter.arm() != "off") return 7;
    try { l.adapter.open(l.g, argv[2]); }
    catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
    std::cout << "verified_nano_r5d=" << l.adapter.arm() << "\n";
    const auto names = vm::NanoRsLoRA::targets();
    unsigned hit = 0, stock = 0, shards = 0;
    for (const auto& t : l.plan.tensors) {
        const auto adapted = names.count(t.name) > 0;
        auto& src = l.adapter.source(l.g, t.name);
        if ((&src != &l.g) != adapted) return 3;
        if (!adapted) { ++stock; continue; }  // don't touch the other ~55 GB
        ++hit;
        for (l.rank = 0; l.rank < 3; ++l.rank) {
            auto q = l.q8(t.name);
            auto* p = src.tensor_data(*src.tensor(t.name));
            std::vector<vm::Segment> rs{{0,t.shape[0]}}, cs{{0,t.shape[1]}};
            if (t.axis == 0) rs = t.seg[l.rank];
            if (t.axis == 1) cs = t.seg[l.rank];
            size_t n = 0;
            // All blocks, not sampled rows. Independent split-and-compare
            // against the canonical GGUF interleaved two-byte-scale wire form.
            for (auto r : rs) for (uint64_t i = r.begin; i < r.begin + r.len; ++i)
                for (auto c : cs) for (auto j = c.begin; j < c.begin + c.len; j += 32, ++n) {
                    auto* block = p + (i * t.shape[1] + j) / 32 * 34;
                    if (std::memcmp(&q.d.at(n),block,2) || std::memcmp(&q.q.at(n*32),block+2,32)) return 4;
                }
            if (n != q.d.size() || n*32 != q.q.size()) return 5;
            src.release(p, src.tensor(t.name)->n_bytes());
            ++shards;
        }
    }
    std::cout << "replaced=" << hit << " unchanged=" << stock << " matched_TP_shards=" << shards << "\n";
    return hit == 29 && shards == 87 && stock ? 0 : 6;
}
