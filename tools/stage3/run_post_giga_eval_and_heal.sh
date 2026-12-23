#!/usr/bin/env bash
# Coordinator entry point. Plans and report replay never inspect the rig or pack.
set -euo pipefail
umask 077
unset BASH_ENV ENV PYTHONHOME PYTHONPATH PYTHONOPTIMIZE PYTHONSAFEPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
HERE=$(dirname -- "$(realpath -- "$0")")
export VJ_SWARM_ROOT=${VJ_SWARM_ROOT:-$HOME/.local/state/vegajet-ds41}
W=${VJ_STAGE3_WORK:-$VJ_SWARM_ROOT/stage3}
PACK=${VJ_MODEL_ROOT:-$VJ_SWARM_ROOT/packs}/v4.1-flash-1214-giga-fitq
CHECK=$HERE/post_giga_checks.py
PY=$(type -P python3)
JUDGE=$HERE/eval50_openai.py
RUN=$HERE/run_stage3b_gpu.sh
export TMPDIR=$W
fail(){ printf 'STOP: %s\n' "$*" >&2; exit 2; }
show(){ printf ' %q' "$@"; printf '\n'; }
usage(){
  printf '%s\n' 'Usage: run_post_giga_eval_and_heal.sh --mode MODE [--dry-run] [options]' \
    '  eval50    [--base-url http://127.0.0.1:8080/v1] [--model ds41] [--out GIGA.json]' \
    '  compare   [--reports D.json E.json GIGA.json]   (offline replay)' \
    '  heal-giga [--fitq-gpu] [--from STAGE]   (GPU fits; host repack unless explicitly opted in)' \
    'Reports default to VJ_STAGE3_WORK; --out must be a new basename there.' \
    'Healing requires GIGA_CERTIFIED=1 VJ_ALLOW_GPU=1 OWNER_READY=1 GUARD=/approved/no-arg-guard.'
}
mode= dry=0 base=http://127.0.0.1:8080/v1 model=ds41 out=GIGA.json gpu_pack=0 start=prepare
reports=("$W/D.json" "$W/E.json" "$W/GIGA.json")
declare -A seen=()
while (($#)); do
  case $1 in
    -h|--help) usage; exit 0;;
    --mode|--base-url|--model|--out|--from|--reports|--fitq-gpu|--dry-run) ;;
    *) fail "unknown option: $1";;
  esac
  [[ ! ${seen[$1]+set} ]] || fail "repeated option: $1"
  seen[$1]=1
  case $1 in
    --dry-run) dry=1;;
    --fitq-gpu) gpu_pack=1;;
    --reports)
      (($# >= 4)) || fail 'need D E GIGA report paths'
      reports=()
      for p in "$2" "$3" "$4"; do
        [[ -n $p && $p != -* ]] || fail 'invalid report path'
        [[ $p == /* ]] || p=$PWD/$p
        reports+=("$p")
      done
      shift 3;;
    *)
      [[ -n ${2:-} && $2 != --* ]] || fail "missing value: $1"
      case $1 in
        --mode) mode=$2;; --base-url) base=${2%/};; --model) model=$2;; --out) out=$2;; --from) start=$2;;
      esac
      shift;;
  esac
  shift
done
if ((dry)) && [[ -z $mode ]]; then mode=eval50; fi
case $mode in eval50|heal-giga|compare) ;; *) usage >&2; exit 2;; esac
for opt in "${!seen[@]}"; do
  case $mode:$opt in
    *:--mode|*:--dry-run|eval50:--base-url|eval50:--out|eval50:--model|compare:--reports|heal-giga:--fitq-gpu|heal-giga:--from) ;;
    *) fail "$opt not valid in $mode";;
  esac
done
[[ $W == /* && $W != / && $(realpath -m -- "$W") == "$W" ]] || fail 'need a canonical private VJ_STAGE3_WORK'
if ((dry)); then
  echo 'DRY RUN: plan only; no pack, server, guard, queue, devices or output writes.'
else
  mkdir -p -- "$W"
  cd -- "$W"
  exec 9<"$W"
  flock -n 9 || fail 'another post-GIGA run is active'
fi

# Check the reviewed bundle in place. Never copy or execute code from the output tree.
(
  cd -- "$HERE"
  printf '%s  SHA256SUMS\n' '2a0f93fef82a14f7e059af3d937463a7868ca99b7e44d90c5a48d319eba5c489' | sha256sum --quiet -c -
  sha256sum --quiet --strict -c SHA256SUMS
)
pack_gate(){
  if ((dry)); then echo "  require $PACK/PACK_VERIFIED + completed pack (no pack.resume)"; return; fi
  "$CHECK" pack
}
if [[ $mode == compare || $mode == eval50 ]]; then
  if [[ $mode == eval50 ]]; then
    [[ $base =~ ^http://(127\.0\.0\.1|localhost|\[::1\]):([1-9][0-9]{0,4})/v1$ ]] && ((BASH_REMATCH[2] <= 65535)) || fail 'expected loopback http://HOST:PORT/v1'
    base=${base/localhost/127.0.0.1}
    [[ $model =~ ^[a-zA-Z0-9][a-zA-Z0-9._:/-]*$ ]] || fail 'invalid model ID'
    [[ $out =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*\.json$ && $out != inputs.json && $out != windows.json ]] || fail 'use a new report basename ending in .json'
    pack_gate
  fi
  if [[ $mode == compare ]]; then
    cmd=("$PY" -B "$JUDGE" --compare "${reports[@]}")
    if ((dry)); then show "${cmd[@]}"; exit 0; fi
    "$CHECK" reports "${reports[@]}"
    exec "${cmd[@]}"
  fi
  cmd=("$PY" -B "$JUDGE" --recipe GIGA --model "$model" --url "$base/chat/completions")
  if ((dry)); then
    echo "  check $base/status before and after: idle VegaJet TP3, ${PACK##*/}, $model"
    show "${cmd[@]}" --out "$W/$out"
    exit 0
  fi
  [[ ! -e $out && ! -L $out ]] || fail "refusing overwrite: $out"
  tmp=$(mktemp -d "$W/.eval50.XXXXXXXX")
  trap 'rm -f -- "$tmp/report.json" "$tmp/status"; rmdir -- "$tmp"' EXIT
  "$CHECK" before "$base" "$model" "$tmp/status"
  "${cmd[@]}" --out "$tmp/report.json"
  "$CHECK" after "$base" "$model" "$tmp/status"
  pack_gate
  ln -T -- "$tmp/report.json" "$W/$out"
  echo "Published $W/$out"
  exit 0
fi

stages=(prepare cap1 native cap2 draft repack cap3 scales verify)
[[ " ${stages[*]} " == *" $start "* && $start != *' '* ]] || fail "invalid stage: $start"
pack_gate
if ((!dry)); then
  [[ ${GIGA_CERTIFIED:-} == 1 && ${VJ_ALLOW_GPU:-} == 1 && ${OWNER_READY:-} == 1 ]] || fail 'need independent GIGA_CERTIFIED=1, VJ_ALLOW_GPU=1 and OWNER_READY=1'
  [[ ${GUARD:-} == /* && -f $GUARD && -x $GUARD && ! $GUARD -ef $CHECK ]] || fail 'need approved absolute no-argument GUARD'
  [[ -z ${GPUQ_TOKEN:-}${GPUQ_CARDS:-}${ROCR_VISIBLE_DEVICES:-}${HIP_VISIBLE_DEVICES:-}${CUDA_VISIBLE_DEVICES:-} ]] || fail 'nested lease or inherited GPU mask'
  [[ ${GIGA_FITQ-$PACK} == "$PACK" ]] || fail 'GIGA_FITQ path mismatch'
  for var in ${!VJ_@} ${!VEGAJET_@} ${!ARMOR_@} ${!STAGE3B_@} ${!GPUQ_@} ${!POST_GIGA_@}; do
    case $var in
      VJ_ALLOW_GPU|VJ_REPO_ROOT|VJ_SWARM_ROOT|VJ_MODEL_ROOT|VJ_SOURCE_DIR|VJ_ENGRAM_DIR|VJ_GUARD_DIR|VJ_CARD_BDFS|VJ_STAGE3_WORK|VJ_STAGE3_PYTHON) ;;
      *) fail "unset inherited $var";;
    esac
  done
  [[ $(type -t gpuq) == file && $(type -P gpuq) == /* ]] || fail 'require gpuq on trusted PATH'
  [[ -x ${VJ_STAGE3_PYTHON:-$PY} && $(type -t bwrap) == file ]] || fail 'missing Stage 3 Python or bwrap'
  "$CHECK" ready
  export GIGA_FITQ=$PACK POST_GIGA_GUARD=$GUARD
  export GUARD=$CHECK
else
  echo '  require GIGA_CERTIFIED=1 VJ_ALLOW_GPU=1 OWNER_READY=1 GUARD=/approved/no-arg-guard; no inherited lease or masks'
  echo '  fresh repack: >=192 GiB free; per lease: gpuq verify + owner GUARD + Card-48 armor --arena-gib 30.2; clean drain then >=40 s cooldown'
fi
for step in "${stages[@]}"; do
  [[ -z $start || $step == "$start" ]] || continue
  start=
  cmd=("$RUN" --format fitq_t3 "$step")
  cards=
  case $step in
    prepare|verify) ;;
    repack)
      if ((gpu_pack)); then
        cmd+=(--fitq-gpu)
        if ((dry)) || [[ ! -e preKD && ! -s .repack/converted.json ]]; then cards=0,1,2; fi
      fi;;
    *) cmd+=(--device cuda:0); cards=1;;
  esac
  label=host
  if [[ -n $cards ]]; then label="gpuq --cards $cards"; fi
  printf '[%s]' "$label"; show "${cmd[@]}"
  if ((dry)); then continue; fi
  "$CHECK" pack
  if [[ -z $cards ]]; then
    "${cmd[@]}"
  else
    "$CHECK" ready
    ticket=$(mktemp -d .admission.XXXXXXXX)
    POST_GIGA_TICKET=$ticket POST_GIGA_CARDS=$cards "${cmd[@]}" || {
      rc=$?; echo "STOP: $step rc=$rc; inspect lease/drain and armor before re-admission. No retries." >&2; exit "$rc"
    }
    "$CHECK" drained "$ticket" "$cards"
    rm -- "$ticket/admitted"
    rmdir -- "$ticket"
    sleep 40
  fi
done
if ((!dry)); then echo "Verified candidate: $W/heal/pack — independent live recertification required."; fi
