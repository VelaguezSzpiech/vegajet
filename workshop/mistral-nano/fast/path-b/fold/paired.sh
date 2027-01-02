set -eu
cd "$B/path-b/fold";export LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib TMPDIR="$PWD/tmp"
ulimit -c 0
mode=$1
shift
sha256sum --quiet -c harness.sha256
for m in "$@"; do
 scope=shape$m.log
 grep -q '1 of 1 functions' "$scope" || continue
 grep -q 'PASS(<=40' "$scope" || exit 1
 grep -q 'no 32-bit multiply' "$scope" || exit 1
 for k in 512 1280 1536 1600 1632 4096;do
   folder="$B/production/q8"
   path="$PWD/co$m/long20_fold$m.co"
   if [[ $mode == sim ]]; then
     export VJ_ALLOW_GPU=0
     SUMMARY="$PWD/ledger/$m-$k.json" nice -n 16 /srv/dev/projects/irongate/sim/forecast "$PWD/sim" "$R/work" "$k" real 256 "$m" "$folder" "$path" >"ledger/$m-$k.log" 2>&1 || { tail -7 "ledger/$m-$k.log";exit 1; }
     grep -m1 'guards exact' "ledger/$m-$k.log"
     sha256sum "$path" "$folder"/long20_b{30,34,38,42}.co cold sim "ledger/$m-$k.json" "ledger/$m-$k.log" >"ledger/$m-$k.sha256"
   else
     [[ $mode == cold && $VJ_ALLOW_GPU == 1 ]]
     sha256sum --quiet -c "ledger/$m-$k.sha256"
     ./cold "$R/work" "$k" real 3072 "$m" "$folder" "$path"
   fi
 done
done
