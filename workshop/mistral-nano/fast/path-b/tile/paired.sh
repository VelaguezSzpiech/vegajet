set -eu
cd "$B/path-b/tile"
export LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib TMPDIR="$PWD/tmp"
mode=$1; tag=$2; m=$3; s=$4; open=$5; shift 5
base="$B/production/q8/long20_"
if [[ $s == 4 && $m -le 8 && $open == 1 ]];then
 ctrl=("${base}open$m.co" once_strip4 256 8192 1)
else
 if [[ $s == 8 ]];then
    n=a11
    if [[ $m -lt 8 ]];then n=b11; if [[ $open == 3 ]];then n=b3;fi
    elif [[ $open == 3 && $((m%4)) != 0 ]];then n=a34
    elif [[ $open == 0 && $m -le 10 ]];then n=a23;fi
 else case "$m" in 12)n=a29;;10)n=a17;;8|9|11)n=a5;;4)n=b2;;*)exit 2;;esac;fi
 ctrl=("${base}$n.co" tile2d 256 0 0)
fi
extra=("$@")
if [[ ${#extra[@]} == 0 && $tag == stock ]];then extra=("${ctrl[@]}");fi
[[ ${#extra[@]} == 5 ]] || { echo "expected module symbol block LDS packed" >&2;exit 2; }
args=("$R/work" "$s" real 64 "$m" "$open" "${ctrl[@]}" "${extra[@]}")
scope="ledger/$tag-$m-$s-$open"
sha256sum --quiet -c harness.sha256
if [[ $mode == sim ]]; then
 export VJ_ALLOW_GPU=0
 SUMMARY="$PWD/$scope.json" nice -n 16 /srv/dev/projects/irongate/sim/forecast "$PWD/sim" "${args[@]}" >"$scope.log" 2>&1 || { tail -7 "$scope.log";exit 1; }
 grep -m1 'CPU/control/new+guards exact' "$scope.log"
 sha256sum "${ctrl[0]}" "${extra[0]}" cold sim "$scope.json" "$scope.log" >"$scope.sha256"
else
 [[ $mode == cold && $VJ_ALLOW_GPU == 1 ]]
 gpuq verify >/dev/null
 sha256sum --quiet -c "$scope.sha256"
 ./cold "${args[@]}"
fi
