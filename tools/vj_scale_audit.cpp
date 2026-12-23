// SPDX-License-Identifier: AGPL-3.0-only
// Audit: for every "*.weight" tensor of an opened safetensors directory that has any scale companion in the
// index, does SafetensorsSet::scale_of() resolve it? Prints resolved/unresolved counts and the alias histogram.
#include "core/safetensors_reader.hpp"
#include <cstdio>
#include <map>
#include <set>
#include <string>
int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: vj_scale_audit DIR\n"); return 2; }
    vegajet::SafetensorsSet s;
    if (!s.open(argv[1])) { std::fprintf(stderr, "open: %s\n", s.error().c_str()); return 1; }
    // Ground truth: every tensor named like a scale grid (".scale") is one expected pair with its stem's weight.
    std::map<std::string, int> alias;
    size_t pairs = 0, resolved = 0, wrong = 0, spurious = 0;
    std::set<std::string> claimed;
    for (const auto& t : s.tensors()) {
        const std::string& n = t.name;
        if (n.size() > 6 && n.compare(n.size() - 6, 6, ".scale") == 0) {
            const std::string w = n.substr(0, n.size() - 6) + ".weight";
            if (!s.tensor(w)) continue;
            ++pairs;
            const auto* sc = s.scale_of(w);
            if (sc && sc->name == n) { ++resolved; ++alias[".scale"]; claimed.insert(n); }
            else ++wrong;
        }
    }
    for (const auto& t : s.tensors())
        if (t.name.size() > 7 && t.name.compare(t.name.size() - 7, 7, ".weight") == 0 && s.scale_of(t.name) &&
            !claimed.count(s.scale_of(t.name)->name)) ++spurious;
    std::printf("tensors=%zu pairs=%zu resolved=%zu unresolved=%zu spurious_other_resolutions=%zu\n",
                s.tensors().size(), pairs, resolved, wrong, spurious);
    return (resolved == pairs && pairs > 0 && spurious == 0) ? 0 : 1;
}
