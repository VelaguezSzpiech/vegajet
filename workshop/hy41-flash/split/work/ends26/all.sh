#!/bin/bash
# all.sh   checks of the committed build: dry run of the card list, planted mistakes and equal lists, replays; ready.ok only if everything passed. Build before: engine26.sh mod engine, plantbuild.sh
cd /srv/dev/projects/hy41-flash/split/work/ends26; O=/srv/dev-bulk/builds/hy41/split10/be2; S=/srv/dev-bulk/builds/hy41/split9/pw; rm -f ready.ok; ok=1; bad() { ok=0; echo "NOT OK: $*"; }
git -C $S diff --quiet HEAD || bad "source not committed"; [ "$(cat $O/COMMIT)" = "$(git -C $S rev-parse HEAD)" ] || bad "engine of another commit"; echo "engine commit $(cat $O/COMMIT)"
cmp <(cd $O/mod; sha256sum *.hsaco) <(cd /srv/dev-bulk/builds/hy41/split10/be/mod; sha256sum *.hsaco) && echo "all modules byte-equal to bundle1920a" || bad modules
RS=rs-dry ARMTOK=1920 ENDS=$(cat cardlist) ENDTOK=8 DRY=$'64 ends --bundle --ends-also attsmall\n64 speed ' ./engine26.sh dry > dry.log 2>&1; [ "$(grep -c '^DRY PASS' dry.log) $(grep -c '^rc=0' dry.log)" = "2 2" ] && echo "dry runs good (card list; default way)" || bad dry
./replays.sh & ./plants.sh; grep -v '^ok ' plants.log; grep -q "^PLANTS bad=0 of 80$" plants.log && [ "$(grep -c '^LISTS .* equal' plants.log)" = 5 ] && [ "$(sed -n 's/^source //p' plants.log)" = "$(cat $O/COMMIT)" ] || bad plants; wait
python3 -B check.py > check.log || bad replays; cat check.log; grep -q "$(sha256sum < $O/SHA256SUMS.engine | cut -c1-64)" rp/BUILD || bad "replay of another build"; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || bad "build changed"
[ "$(python3 -B /srv/dev/projects/hy41-flash/prefill/work/decode_stamp.py $S)" = 0875ce182ba98bf5 ] || bad "decode stamp"
[ $ok = 1 ] && { sha256sum $O/SHA256SUMS.engine > ready.ok; echo "READY"; } || echo "NOT READY"
