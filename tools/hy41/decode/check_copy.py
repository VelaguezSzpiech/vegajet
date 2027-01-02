# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the two actual D01 host fragments, not a second copy of the gate."""
from pathlib import Path

rows = Path('tools/hy41_engine_rows.inc').read_text()


def fragment(start, end):
    if rows.count(start) != 1:
        raise ValueError(start)
    i = rows.index(start)
    return rows[i:rows.index(end, i)]


print(r'''
#include "core/hy41_copy_draft.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <random>
using namespace vegajet::hy41;
struct Counted : CopyDraftIndex {
    unsigned calls = 0;
    uint32_t lookup(const std::vector<uint32_t>& t, uint32_t want, uint32_t* d) {
        ++calls;
        return CopyDraftIndex::lookup(t,want,d);
    }
};
static unsigned checks;
static void request(std::vector<uint32_t> tokens, unsigned budget, bool eligible) {
    uint32_t pos = tokens.size()-1, last_pos = pos + budget;
''')
print(fragment('CopyDraftIndex copy_index;', '#ifdef').replace('CopyDraftIndex', 'Counted'))
print(r'''
    assert(index_copy == eligible);
    struct { bool copy; } A;
    struct { bool drafts; } ask;
    struct { bool serving; bool on() const { return serving; } } serve;
    for (unsigned round = 0; round < 12; ++round) {
        for (unsigned mask = 0; mask < 8; ++mask) for (unsigned k = 1; k <= 4; ++k) {
            A.copy = mask & 1; ask.drafts = mask & 2; serve.serving = mask & 4;
            const bool allowed = A.copy && k > 1 && (!serve.serving || ask.drafts);
            uint32_t copied[4], ref[4]; memset(copied,0xa5,sizeof copied); memcpy(ref,copied,sizeof ref);
            const auto before = copy_index.calls;
''')
print(fragment('uint32_t match = 0;', 'if (match)'))
print(r'''
            assert(copy_index.calls == before + (allowed && eligible));
            assert(match == (allowed ? copy_drafts(tokens,k-1,ref) : 0));
            assert(!memcmp(ref,copied,sizeof ref));
            ++checks;
        }
        // Append committed tokens only. Never index a rejected speculative tail.
        for (unsigned j = 0; j <= round%4; ++j) tokens.push_back(tokens[tokens.size()-17]);
    }
}
int main() {
    std::mt19937 rng(1229);
    std::vector<uint32_t> ids(60001);
    for (auto& x : ids) x = rng();
    for (const char* flag : {"unset", "", "0", "true", "01", "1"}) {
        if (!strcmp(flag,"unset")) unsetenv("VJ_HY41_COPY_INDEX");
        else setenv("VJ_HY41_COPY_INDEX",flag,1);
        for (unsigned n : {0, 63, 64}) request(ids,n,n == 64 && !strcmp(flag,"1"));
    }
    ids.pop_back(); request(ids,128,false);
    for (unsigned length : {200000u,980144u}) {
        ids.resize(length+1);
        for (auto& x : ids) x = rng();
        for (unsigned branch = 0; branch < 3; ++branch) {
            // Same-length divergent branches, then rewind; each enters a fresh request scope.
            if (branch == 2) ids.resize(ids.size()-4096);
            std::copy_n(ids.begin()+1234+branch*100,16,ids.end()-16);
            request(ids,128,true);
        }
    }
    printf("PASS %u host fragment checks: switch, admission, growth, new request after branch/rewind\n",checks);
}
''')
