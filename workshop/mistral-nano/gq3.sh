#!/bin/sh
# gq3.sh PURPOSE MAXSEC cmd...: three-card job of the Mistral Nano lanes, one at a time across all lanes (agreed with the
# DeepSeek session, 2026-12-22, so both sessions alternate). Retries only when no grant was given.
B=/srv/dev-bulk/builds/m5n; exec 9> $B/.gq3.lock; flock 9
p=$1; m=$2; shift 2; e=$B/.gq3_$p.err
for i in 1 2 3 4 5 6; do
  gpuq run --cards 0,1,2 --wait 1500 --max-sec $m --stop-on-disconnect --purpose $p -- "$@" 2> $e 9>&-; rc=$?
  if [ $rc -ne 0 ] && grep -qE 'not drained|no grant' $e; then sleep 8; continue; fi
  break
done
tail -2 $e >&2; exit $rc
