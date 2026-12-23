// SPDX-License-Identifier: AGPL-3.0-only
// --dump-hidden npz writer: structure checked here by re-parsing the zip + .npy headers (numpy readability is checked by the
// python half of the test when numpy is available).
#include "core/ds41_dump_hidden.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "dump_hidden_test.npz";
    CHECK(dumphidden::key_for(3, -1) == "h_layer_3");
    CHECK(dumphidden::key_for(3, 0) == "h_layer_3_decode0" && dumphidden::key_for(9, 1) == "h_layer_9_decode1");
    dumphidden::Sink s(path);
    std::vector<float> h(4 * 5, 0.0f);
    for (size_t i = 0; i < h.size(); ++i) h[i] = float(i) * 0.5f - 3.0f;
    s.hidden(0, -1, {1, 5, 4}, h.data());
    s.hidden(0, 0, {1, 1, 4, 5}, h.data());
    s.tokens({0, 7, 9});
    std::string err;
    CHECK(s.flush(&err));
    std::ifstream in(path, std::ios::binary);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(in)), {});
    CHECK(b.size() > 100 && b[0] == 'P' && b[1] == 'K');
    // end-of-central-directory: 3 members
    CHECK(b.size() > 22 && std::memcmp(b.data() + b.size() - 22, "PK\x05\x06", 4) == 0);
    uint16_t n;
    std::memcpy(&n, b.data() + b.size() - 22 + 10, 2);
    CHECK(n == 3);
    const std::string all(b.begin(), b.end());
    CHECK(all.find("h_layer_0.npy") != std::string::npos && all.find("h_layer_0_decode0.npy") != std::string::npos && all.find("tokens.npy") != std::string::npos);
    CHECK(all.find("'descr': '<f4'") != std::string::npos && all.find("'shape': (1,5,4)") != std::string::npos && all.find("'descr': '<i4'") != std::string::npos);
    CHECK(std::strcmp(dumphidden::kMarker, "ds41-dump-hidden/1") == 0);
    std::printf(fails ? "FAILED %d\n" : "OK\n", fails);
    return fails ? 1 : 0;
}
