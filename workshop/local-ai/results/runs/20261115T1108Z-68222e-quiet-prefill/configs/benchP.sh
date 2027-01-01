#!/usr/bin/env bash
# Track D2 prefill pipeline: serial vs piped, 3 interleaved rounds (each run is 3 bench rounds; median kept).
# A single-chunk prompt cannot overlap, so pp512 is measured at --chunk 256 (2 chunks) and 128 (4 chunks), and long
# prompts at 512 / 1024. Ideal speedup with k equal chunks is 2k/(k+1): 1.33x (2), 1.6x (4), 1.78x (8).
set -uo pipefail; HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/common.sh"
CASES=${CASES:-"512:512 512:256 512:128 2048:512 4096:512 4096:1024"}
res="$OUT/benchP.tsv"; : > "$res"
for r in 1 2 3; do for cs in $CASES; do pp=${cs%%:*}; c=${cs##*:}; for p in 0 1; do
  log="$OUT/benchP-pp$pp-c$c-p$p-r$r.log"
  CHUNK=$c run_engine "$log" STRATA_DENSE_MMQ=1 STRATA_Q36_PREFILL_PIPE=$p -- --bench-pp $pp --bench-tg 8
  echo -e "pp$pp\tchunk$c\tpipe$p\t$r\t$(pp_of "$log")" | tee -a "$res"
done; done; done
echo "== medians (case serial piped speedup)"
python3 - "$res" <<'PY'
import sys,statistics as s,collections as c
d=c.defaultdict(list)
for l in open(sys.argv[1]):
    a=l.rstrip('\n').split('\t')
    if len(a)>4 and a[4] not in ('','NA'): d[(a[0],a[1],a[2])].append(float(a[4]))
for k in sorted({(a,b) for a,b,_ in d}, key=lambda z:(int(z[0][2:]),int(z[1][5:]))):
    s0=d.get(k+('pipe0',)); s1=d.get(k+('pipe1',))
    m0=s.median(s0) if s0 else None; m1=s.median(s1) if s1 else None
    print(k[0],k[1],m0,m1,f"{m1/m0:.2f}x" if m0 and m1 else 'NA')
PY
