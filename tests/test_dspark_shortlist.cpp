// SPDX-License-Identifier: AGPL-3.0-only
#include "core/dspark_shortlist.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>
#include <unistd.h>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "tests/data/dspark_shortlist_32k.bin";
    dspark::Shortlist s;
    std::string why;
    if (!dspark::load(path, &s, &why)) { std::printf("load: %s\n", why.c_str()); return 1; }
    CHECK(s.n == 32768 && s.vocab == 129280 && s.n_ranks == 3);
    CHECK(s.rank_count[0] == 10944 && s.rank_count[1] == 10944 && s.rank_count[2] == 10880);
    CHECK(s.rank_offset[0] == 0 && s.rank_offset[1] == 10944 && s.rank_offset[2] == 21888);
    CHECK(dspark::balanced(s));
    auto want_counts = dspark::balanced_rank_counts(32768, 3);
    CHECK(want_counts.size() == 3 && want_counts[0] == 10944 && want_counts[1] == 10944 && want_counts[2] == 10880);
    CHECK(s.ids.front() == 0 && s.inverse[s.ids[100]] == 100);
    // env gate: off by default, object named when armed
    unsetenv(dspark::kEnvVar);
    CHECK(dspark::object_if_armed() == nullptr);
    setenv(dspark::kEnvVar, path.c_str(), 1);
    CHECK(std::string(dspark::object_if_armed()) == "vj_dspark_shortlist_argmax.hsaco");
    // The compact head can gather rows from all three target shards, even
    // when the destination stripe ends in the middle of a source shard.
    const uint8_t bytes[] = {0, 9, 1, 8, 2, 7, 3, 6, 4, 5, 5, 4};
    const std::vector<dspark::RowPlane> planes{{0, 2, bytes, 4}, {2, 3, bytes + 4, 6}, {5, 1, bytes + 10, 2}};
    uint8_t compact[8]{};
    CHECK(dspark::gather_plane(planes, {0, 2, 4, 5}, 2, compact, sizeof compact));
    const std::vector<uint8_t> expected{0, 9, 2, 7, 4, 5, 5, 4};
    CHECK(std::vector<uint8_t>(compact, compact + sizeof compact) == expected);
    CHECK(!dspark::gather_plane(planes, {0, 6}, 2, compact, sizeof compact));
    CHECK(!dspark::gather_plane(planes, {0, 2, 5}, 2, compact, 5));
    // damaged files are refused
    std::ifstream in(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(in)), {});
    char tmp[] = "dspark-shortlist-damaged-XXXXXX";
    const int fd = mkstemp(tmp);
    if (fd < 0) return 1;
    close(fd);
    auto write_bad = [&](const std::vector<char>& v) { std::ofstream o(tmp, std::ios::binary); o.write(v.data(), std::streamsize(v.size())); };
    std::vector<char> bad = b;
    bad[128 + 4] = bad[128 + 0];  // ids[1] := ids[0] low byte -> not strictly ascending
    bad[128 + 4] = char(0);
    bad[128 + 5] = char(0); bad[128 + 6] = char(0); bad[128 + 7] = char(0);
    write_bad(bad);
    CHECK(!dspark::load(tmp, nullptr, &why));
    bad = b; bad.resize(b.size() - 4);
    write_bad(bad);
    CHECK(!dspark::load(tmp, nullptr, &why));
    bad = b; bad[0] = 'X';
    write_bad(bad);
    CHECK(!dspark::load(tmp, nullptr, &why));
    std::remove(tmp);
    std::printf(fails ? "FAILED %d\n" : "OK (n=%u, ranks %u/%u/%u)\n", fails ? fails : s.n, s.rank_count[0], s.rank_count[1], s.rank_count[2]);
    return fails ? 1 : 0;
}
