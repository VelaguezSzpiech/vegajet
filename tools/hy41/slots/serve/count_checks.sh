#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Replay the exact CPU-only graph fixture with both relay-age settings.
set -euo pipefail
umask 077
ulimit -c 0
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
bulk="$1/slots/serve"
out="$2"
project="${DEV_PROJECTS:?}/hy41-flash"
[[ "$bulk" == "${DEV_BULK:?}/builds/hy41/cert-1229-1229/slots/serve" && "$out" == "$bulk/"* ]]
[[ "$(realpath -m "$out/..")" == "$(realpath "$bulk")" && ! -e "$out" ]]
mkdir "$out"
export TMPDIR="$out"
cd "$bulk/tag-host-a1/source"
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../guard.sha256
sha256sum "$0" "$bulk/proof-v1/graph.cpp" ../verified.sha256 > "$out/inputs.sha256"
python3 -B - "$bulk/proof-v1/graph.cpp" "$out/graph.cpp" <<'PY'
import hashlib, sys
from pathlib import Path
src = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(src).hexdigest() != '528d2c049a6f87c626e46984199dc9889480dbdb3241e0a8de4cb8644c735f11':
    raise ValueError('changed CPU graph fixture')
s = src.decode()
def change(old, new):
    global s
    if s.count(old) != 1: raise ValueError('drift '+old)
    s = s.replace(old, new)
change('            std::set<uint64_t> destinations;',r'''
            if (fused) {
                for (bool relay_age : {false,true}) {
                    auto actual=opt;
                    actual.relay_one=relay_age;
                    std::vector<RowLaunch> merged;
                    if (!rows_merge(lists, bar, actual, merged, &why)) throw std::runtime_error(why);
                    size_t rows=0, checks=0, walk=0;
                    for (auto list:lists) rows+=list->size();
                    for (const auto& q:merged) if (q.rows!=1u ||
                        !std::strncmp(q.x.kernel,"vj_hy41_site4_rows",18) ||
                        !std::strcmp(q.x.kernel,"vj_hy41_site4_send64_mix")) {
                        ++checks;
                        if (split_first_is_walk(q.x)) {
                            assert(split_first_walk_rows(q.x)==16u);
                            ++walk;
                        }
                        assert(std::strcmp(q.x.kernel,"vj_hy41_site4_send64_mix"));
                    }
                    std::cout<<"COUNTS "<<k<<" "<<c<<" "<<relay_age<<" "<<rows<<" "<<checks<<" "<<walk<<"\n";
                }
            }
            std::set<uint64_t> destinations;''')
change('auto marks = stripes.route(run,r.rank,check,scalar);',r'''
                        const auto prior=checked;
                        auto marks = stripes.route(run,r.rank,check,scalar);
                        if (fused) std::cout<<"ROUTED "<<run.width()<<" "<<checked-prior<<"\n";''')
Path(sys.argv[2]).write_text(s)
PY
read -r size model < "$VEGAJET_HY41_PIN/models.size"
test "$(stat -c %s -- "$model")" = "$size"
"$project/heavy.sh" clang++ -std=c++20 -Wall -Wextra -Werror -pedantic -isystem . -isystem include \
    -O1 "$out/graph.cpp" core/gguf_reader.cpp -pthread -o "$out/check-counts"
"$project/heavy.sh" "$out/check-counts" "$model" > "$out/graph.log"
grep -v -E '^(COUNTS|ROUTED) ' "$out/graph.log" | cmp - "$bulk/proof-v1/graph-opt.log"
sha256sum --quiet -c "$out/inputs.sha256"
cd "$out"
grep -E '^(COUNTS|ROUTED) ' graph.log | sort | uniq -c > counts.txt
cat counts.txt
sha256sum graph.cpp graph.log check-counts counts.txt inputs.sha256 > evidence.sha256
sha256sum --quiet -c evidence.sha256
sha256sum evidence.sha256
