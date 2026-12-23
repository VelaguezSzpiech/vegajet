// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_engram_overlay.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unistd.h>

namespace {
using namespace vegajet;
void check(bool ok) { if (!ok) std::abort(); }

// Keep both absolute offsets and the file size identical in every case.
void probe(std::string weight, std::string scale, bool parse, bool match) {
    char path[] = "engram-overlay-XXXXXX";
    int fd = ::mkstemp(path);
    check(fd >= 0 && ::close(fd) == 0);
    std::string h = "{" + weight + ",\"data_offsets\":[0,256]}," + scale + ",\"data_offsets\":[256,264]}}";
    check(h.size() <= 256);
    h.resize(256, ' ');
    std::ofstream out(path, std::ios::binary);
    out.write("\0\1\0\0\0\0\0\0", 8) << h << std::string(264, '\0');
    out.close();
    check(out.good());
    SafetensorsSet shard;
    uint64_t size = 0;
    const bool opened = shard.open_overlay_file(path, size);
    check(::unlink(path) == 0 && opened == parse);
    if (!opened) return;
    check(size == 528);
    check(vmds41::matches_engram_overlay(shard, {1, path, 264, 520, 1}) == match);
    check(!vmds41::matches_engram_overlay(shard, {1, path, 264, 521, 1}));
}
} // namespace

int main() {
    const auto w = R"("layers.1.engram.embed.weight":{"dtype":"F8_E4M3","shape":[1,256])";
    const auto s = R"("layers.1.engram.embed.scale":{"dtype":"F8_E8M0","shape":[1,8])";
    probe(w, s, true, true);
    probe(R"("wrong":{"dtype":"XYZ","shape":[1])", R"("other":{"dtype":"F32","shape":[1])", false, false);
    probe(R"("wrong":{"dtype":"XYZ","shape":[256])", s, false, false);
    probe(w, R"("other":{"dtype":"F32","shape":[1])", false, false);
    probe(R"("bad":{"dtype":"F32","shape":[4611686018427387904,4])", s, false, false);
    probe(R"("layers.2.engram.embed.weight":{"dtype":"F8_E4M3","shape":[1,256])", s, true, false);
    probe(w, R"("layers.1.engram.embed.scale":{"dtype":"I8","shape":[1,8])", true, false);
    probe(R"("layers.1.engram.embed.weight":{"dtype":"F8_E4M3","shape":[2,128])", s, true, false);
    std::puts("PASS: valid Engram pair accepted; spoofed and inconsistent descriptors rejected");
}
