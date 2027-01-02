set -euo pipefail
umask 077
D=/srv/dev-bulk/builds/hy41/cert-1229-1229
R=/srv/dev/projects/hy41-flash
act=/srv/dev/projects/vj-hy41-cert-1229/tools/hy41/campaign/activate.py
pack=$D/phase1bq5b-candidate
old=0bce1171b63ce2ac4fe5dde56b0a45199650e2bd5be3ceab15af8814e263abcf
new=32e2a4e9affd37bc068ee43a021fd39a32b9167fbe090c31a3fe3b77ff3fd645
test ! -e "$pack"
cp -a passive "$pack"
chmod 0700 "$pack"
chmod 0500 "$pack/vegajet-run" "$pack/build/engines/hy41/hy41_flash"
exec 5>"$R/.heavy2.lock" 6>"$R/.heavy3.lock" 7>"$R/.heavy4.lock"
for fd in 5 6 7; do flock -n "$fd"; done
gpuq explain --cards 0,1,2 || test "$?" = 3
python3 -IB "$act" "$pack" "$old" "$new" "$D/phase1bq5b-stage.jsonl"
restore() {
  python3 -IB "$act" "$pack" "$new" "$old" "$D/phase1bq5b-restore.jsonl" || { echo 'RESTORE FAILED'; exit 3; }
}
trap restore EXIT
L=/srv/dev-bulk/builds/hy41/prod/live
grep -qx prod "$R/lanes.cards"
(cd "$R"; python3 -B loop.py gate prod -)
(cd "$R/prod/work"; vj check hy41 -c 0,1,2 -- "$L/serve.sh" check)
for u in gpuq-safety vifted mi50-guard mi50-vrmem1-watch; do systemctl is-active --quiet "$u"; done
gpuq explain --cards 0,1,2 || test "$?" = 3
python3 -IB bench.py
