#!/bin/bash
# One command; all diagnostics are on stderr or in score-VARIANT.log.
set -euo pipefail
cd "$(dirname "$0")"
v=${1:?use: score.sh VARIANT}; flags=
# eng24 v-gu53.txt, one measured step includes no speculative down changes.
# Retain the fully scored module set: a newer HIP source may not recompile
# to the historical module. Verify both the alias payloads and active files.
if [[ $v =~ ^(eng19|eng24|downsl384|role6|g2|g3|g6)(/(16|18|21|22|22_18|23))?$ ]];then
 D=/srv/dev-bulk/builds/hy41/astra/down
 M=$D/../../draft2/eng24/mod
 exec 8>"$D/score.lock"; flock 8
 arm=${v%%/*}; log=score8-${v//\//-}.log
 if [[ $arm == role6 ]];then bash build8.sh >&2; python3 -B role6_map.py >&2; fi
 if [[ $arm == g* ]]; then bash gu-build.sh "$arm" >&2; fi
 bash alias7.sh >&2
 for f in "$D"/hand-{52,53}/mod/*.hsaco; do
  [[ $f == *v52_gu_s64_sl_21.hsaco ]] || cmp "$f" "$M/${f##*/}"
 done
 for f in "$D"/../../draft2/eng18/mod/vj_hy41_{down_sl_??,gu_s64_sl_22_18}.hsaco; do cmp "$f" "$M/${f##*/}";done
 export OPENBLAS_NUM_THREADS=1 SIM_WORKERS=1
 ../../sim.sh timeout 1800 python3 -B fill.py >&2
 ../../light.sh timeout 480 python3 -B prepack_gu.py >&2
 ../../light.sh timeout 480 python3 -B prepack.py >&2
 if [[ $v != eng19 ]];then ../../sim.sh timeout 2700 python3 -B race8.py >&2; fi
 exec ../../sim.sh timeout 2700 python3 -B score8.py "$v" 2>"$log"
fi
# Retained only to reproduce prior rounds. Never start a v1 sweep for new work.
[[ ${HISTORICAL_ONLY:-0} == 1 ]] || { echo 'Use eng24, downsl384 or g2/g3/g6[/format] with score v2' >&2; exit 2; }
if [[ $v == combo:* ]];then
 IFS=: read -r label gu x y z extra <<<"$v"
 [[ -z $extra ]] || exit 2
 IFS=, read -ra forms <<<"$gu"
 [[ ${#forms[@]} == 1 || ${#forms[@]} == 6 ]] || exit 2
 declare -A compiled=()
 for n in "${forms[@]}" "${x:-768_la}" "${y:-768_l}" "${z:-768_s}";do
  [[ $n == base ]] && continue
  [[ $n =~ ^(g1_[a-z]+|768(_[a-z]+)?)$ ]] || exit 2
  [[ ${compiled[$n]:-} == y ]] && continue
  COMPILE_ONLY=1 ./score.sh "$n"; compiled[$n]=y
 done
 export OPENBLAS_NUM_THREADS=1 SIM_WORKERS=1
 exec 8>/srv/dev-bulk/builds/hy41/astra/down/score.lock; flock 8
 ../../light.sh timeout 480 python3 -B prepack.py >&2
 ../../light.sh timeout 480 python3 -B prepack_gu.py >&2
 ../../sim.sh timeout 1800 python3 -B fill.py >&2
 exec ../../sim.sh timeout 1800 python3 -B meter.py "$v" 2>"score-$v.log"
fi
if [[ $v == mix:* ]];then
 IFS=: read -r name a b c extra <<<"$v"
 [[ -z $extra && $a == 768* && $b == 768* && $c == 768* ]] || exit 2
 for n in "$a" "$b" "$c"; do COMPILE_ONLY=1 ./score.sh "$n";done
 exec ../../sim.sh timeout 1800 env OPENBLAS_NUM_THREADS=1 python3 -B meter.py "$v" 2>"score-$v.log"
fi
case $v in
 768|384|192|96|g1|g2|g3|g6|g1_b|g1_e|g1_t|g1_be|g1_bt|g1_bet|g1_p|g1_bp|g1_bep|g1_betp|g1_bpd|g1_pd|g1_bpr|g1_bprd|g1_pr|g1_prd|g1_bepd|g1_betpd|g1_bpx|g1_bpy|g1_px|g1_py) ;;
 768_[rjf]*) source ./ahead7.sh; ahead_flags "$v";;
 768_w|192_w) flags=-DVJ_SL_WINNER;;
 768_s|192_s) flags=-DVJ_SL_STRIPS;;
 768_l) flags=-DVJ_SL_SEPARATE;;
 768_a) flags=-DVJ_SL_EARLY;;
 768_la) flags='-DVJ_SL_SEPARATE -DVJ_SL_EARLY';;
 768_ws) flags='-DVJ_SL_WINNER -DVJ_SL_STRIPS';;
 768_wl) flags='-DVJ_SL_WINNER -DVJ_SL_SEPARATE';;
 768_wa) flags='-DVJ_SL_WINNER -DVJ_SL_EARLY';;
 *) echo "unknown variant $v" >&2; exit 2;;
esac
D=/srv/dev-bulk/builds/hy41/astra/down
mkdir -p "$D"
export OPENBLAS_NUM_THREADS=1 SIM_WORKERS=1 TMPDIR=$D
log=score-$v.log
if [[ $v == g* ]]; then bash gu-build.sh "$v" >"$log" 2>&1; else BUILD_ONLY=1 FLAGS="$flags" bash down.sh "$v" >"$log" 2>&1; fi
if [ "${COMPILE_ONLY:-0}" = 1 ]; then exit 0; fi
exec 8>"$D/score.lock"; flock 8
../../light.sh timeout 480 python3 -B prepack.py >>"$log" 2>&1
if [[ $v == g* ]]; then ../../light.sh timeout 480 python3 -B prepack_gu.py >>"$log" 2>&1; fi
../../sim.sh timeout 1800 python3 -B fill.py >>"$log" 2>&1
../../sim.sh timeout 1800 python3 -B meter.py "$v" 2>>"$log"
