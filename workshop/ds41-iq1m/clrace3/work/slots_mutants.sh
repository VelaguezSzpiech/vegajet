#!/bin/bash
# slots_mutants.sh : each fault put into a copy of Cache::restart must be caught by tests/test_ram_slots.cpp (assert, wrong bytes or address sanitizer)
B=/srv/dev-bulk/builds/ds41-iq1m-clrace3; S=$B/slots; export TMPDIR=$B/tmp; n=0; bad=0
m() { local d=$B/t/mut$n; n=$((n+1)); rm -rf $d; mkdir -p $d/core/offload; cp $S/core/offload/*.hpp $d/core/offload/
 python3 - "$d/core/offload/ram_cache.hpp" "$2" "$3" <<'P' || { echo "MUTANT $1: pattern not found"; bad=$((bad+1)); return; }
import sys
p,a,b=sys.argv[1:]; s=open(p).read(); i=s.index('Result restart('); j=s.index('size_t ordinary(',i); t=s[i:j]
if t.count(a)!=1: sys.exit(1)
open(p,'w').write(s[:i]+t.replace(a,b)+s[j:])
P
 g++ -std=c++17 -O1 -fsanitize=address,undefined -I$d -I$S -I$S/include $S/tests/test_ram_slots.cpp -o $d/t -lpthread 2>$d/err || { echo "MUTANT $1: does not compile"; bad=$((bad+1)); return; }
 if timeout 100 $d/t >$d/log 2>&1; then echo "MUTANT $1: SURVIVED"; bad=$((bad+1)); else echo "MUTANT $1: caught ($(grep -m1 -oE "Assertion.{0,70}|Sanitizer: [a-z-]+" $d/log))"; fi; }
m "open leases ignored" 'if (!handles.empty()) return Result::busy;' ''
m "copies under way not waited for" 'if (e.pending) ok = finish(e) && ok;' 'if (e.pending) { e.pending=false; }'
m "one slot too many" '++ < n' '++ <= n'
m "contents kept" 'bank.index.clear();' ''
m "ages kept" 'e.age = 0; e.refs = 0;' 'e.refs = 0;'
m "lent slots given again after the context took them" 'e.slot.safe_tokens >= high_water' 'true'
m "lent slots lost" 'e.slot.safe_tokens >= high_water' 'false'
m "guess list kept" 'bank.guesses.clear();' ''
m "link load kept" 'bank.queued = 0;' 'bank.queued += 1;'
m "failed copy swallowed" 'return ok ? Result::ok : Result::failed;' 'return Result::ok;'
m "too many slots accepted" 'if (ordinary(r) < n) return Result::invalid;' ';'
echo "$n mutants, $bad not caught"; [ $bad = 0 ]
