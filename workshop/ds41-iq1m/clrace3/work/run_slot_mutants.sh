#!/bin/bash
# run_slot_mutants.sh   Does tests/test_ram_early.cpp notice the three faults the early fetch was suspected of? Each is put into a copy of ram_cache.hpp; the test must fail there and pass on the real file.
set -u; W=/srv/dev/projects/ds41-iq1m/clrace3/work; S=$W/../src; T=$W/tmp/mut; mkdir -p "$T"
go() { # name, python replacement pair
  mkdir -p "$T/$1/core/offload"; cp "$S"/core/offload/ram_*.hpp "$T/$1/core/offload/"
  python3 -I - "$T/$1/core/offload/ram_cache.hpp" "$2" "$3" <<'P' || exit 1
import sys
p,a,b=sys.argv[1:]; s=open(p).read()
if a: assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b); open(p,'w').write(s)
P
  g++ -std=c++17 -O1 -g -I"$T/$1" -I"$S" -I"$S/include" "$S/tests/test_ram_early.cpp" -o "$T/$1/t" -lpthread || { echo "BUILD FAIL $1"; return; }
  if timeout 100 "$T/$1/t" >"$T/$1/log" 2>&1; then echo "$1: test PASSES"; else echo "$1: test FAILS at $(grep -m1 -o 'cpp:[0-9]*:.*' "$T/$1/log" | cut -c1-150)"; fi; }
go real "" ""
go use_before_all_bytes 'return hit != bank->second.index.end() && !hit->second->pending && hit->second->age != 0;' 'return hit != bank->second.index.end() && hit->second->age != 0;'
go no_wait_for_running_copy 'return finish(*h->entry) ? Result::ok : Result::failed;' 'return Result::ok;'
go slot_given_away_while_read 'if (guessing && e->age && e->age + guess_keep > clock) continue;' 'if (guessing) for (auto& q : entries) if (q.refs && !q.pending && q.slot.rank == r) { e = &q; break; }'
go old_copy_still_writing 'if (chosen->pending && !finish(*chosen)) { bank.put(*chosen); return Result::failed; }' 'if (chosen->pending) { bank.queued -= sources.at(chosen->key).bytes; chosen->pending = false; }'
