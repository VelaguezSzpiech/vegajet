#!/bin/bash
# After integrated.sh: additional Q5 stand-in checks only, no card access.
set -eu
cd /srv/dev/projects/hy41-flash/spb/src
O=$DEV_BULK/builds/hy41/s1227b/spb
export TMPDIR=$O/int/tmp
args=()
for n in 2047 2048 2049 8191 36863 36864 36865 190463 196608 262144 524289 980144 1048568; do
  for g in 2 3 4 5; do args+=(sw-at-$(((n-1)/128*128))-B$n-$g:zeros=$n:$g:); done
done
args+=(sw-at-1048448-Bend:zeros=1048576:0:)
log=$O/int/${1:-stress-repeat}.log; test ! -e "$log"
MEM=4G JUNK=1 ARG_CHECK=1 SLIDE_K=127 VJ_HY41_FAR_ONE=1 VJ_HY41_RMP=1 VJ_HY41_FAR_QUERY=1 VJ_HY41_DIRECT=4 VJ_HY41_PATCH_CHECK=1 LIMIT=300 WAY=31 EXTRA='--cache q5 --prompt-rows 128' bash ../work/replay-int.sh "$log" 1048576 "${args[@]}"
grep -q '^rc=0' "$log" && grep -q '^JUNK CHECK PASS$' "$log" && test "$(grep -c '^BITS entry' "$log")" = 53 && ! grep -Eq 'FATAL|JUNK FAIL|outside every buffer of the card: [1-9]|[1-9][0-9]* outside their buffer|different [1-9]' "$log"
