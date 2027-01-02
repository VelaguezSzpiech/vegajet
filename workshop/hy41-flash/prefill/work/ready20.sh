#!/bin/bash
# ready20.sh   engine_v20 (release version, same8 is the default): build, dry runs, refusals, replays. CPU only. ready20.ok is written only when everything passed for exactly this build.
cd /srv/dev/projects/hy41-flash/prefill/work; unset VJ_REAL_READS; export LANE=heavy EXPECT=replay B=/srv/dev-bulk/builds/hy41; O=$B/prefill/engine_v20; ok=1; no() { ok=0; echo "NOT OK: $*"; }
[ -n "${SKIP_BUILD:-}" ] || { ./build_engine20.sh mod engine > build20.log 2>&1 && grep -q '^DONE mod engine' build20.log || { grep -E ' error: |refused' build20.log | head -5; tail -3 build20.log | cut -c1-300; echo "build failed"; exit 1; }; }
git -C ../src-v20 diff --quiet HEAD || no "source not committed"; [ "$(python3 -B decode_stamp.py ../src-v20)" = 0875ce182ba98bf5 ] || no "decode stamp"
n=0; for f in $O/mod/*.hsaco; do cmp -s $f $B/plain/engine_same1/mod/$(basename $f) && n=$((n+1)) || no "$(basename $f) is not that of engine_same1"; done; echo "$n modules byte-equal to engine_same1 (approved run same1920a)"
DRY=$'64 speed\n64 speed --exact64\n64 speed --whole\n64 ends\n64 arms --arm-list whole,exact64,same8' ./build_engine20.sh dryarms > dry20.log 2>&1; d=$(grep -c 'DRY PASS' dry20.log); echo "dry PASS: $d of 5; $(grep '^WAY' dry20.log | tr '\n' ' ')"; [ $d = 5 ] && ! grep -q FATAL dry20.log || { no dry; grep -m3 FATAL dry20.log; }
[ "$(grep '^WAY' dry20.log | tr '\n' ' ')" = "WAY same8 WAY exact64 WAY same8 " ] || no "default or way back"
rep() { local f=$1 want=$2; shift 2; "$@" ./build_engine20.sh replay > $f 2>&1; local rc; rc=$(grep '^rc=' $f | tr '\n' ' '); echo "$f: $rc(expected $want)"; [ "$rc" = "$want" ] && ! grep -q 'FATAL' $f || { no $f; grep -m3 FATAL $f | cut -c1-300; }; grep -E '^(EXPERTS [0-9]|SITES|PIECES)' $f | sort | uniq -c; }
# zeros from the stand-in: the text ends can never pass there (rc 5 on purpose), every length must say equal and "stand-in"
rep replay20a.log "rc=0 " env ARMTOK=1920 REPLAYS=$'64 arms --arm-list exact64,same8 --check-ahead'
rep replay20s.log "rc=0 rc=0 " env ARMTOK=1920 REPLAYS=$'64 arms --arm-list whole,exact64,same8 --check-ahead\n64 speed --exact64'
rep replay20e.log "rc=5 " env ARMTOK=384 PAUSE=0 ENDS=0:63 ENDTOK=2 REPLAYS=$'64 ends'
[ "$(grep -c '^END .*last logits equal, .* equal (all logits are zero' replay20e.log)" = 64 ] && [ "$(grep -c '^END .*tokens and best logits equal' replay20e.log)" = 64 ] && ! grep -q DIFFER replay20e.log || no "not all 64 lengths"
rep replay20p.log "rc=5 " env ARMTOK=384 PAUSE=0 ENDS=0,1,2,3,4 ENDTOK=2 REPLAYS=$'64 ends --plant-ends'
echo "planted: $(grep '^END .*DIFFER' replay20p.log | cut -c1-170)"; [ "$(grep -c '^END 1 .*last logits DIFFER' replay20p.log)$(grep -c '^END 2 .*caches .* DIFFER' replay20p.log)$(grep -c '^END 3 .*best logits DIFFER' replay20p.log)$(grep -c '^END .*DIFFER' replay20p.log)" = 1113 ] || no plants
grep -h '^PIECES' replay20e.log | grep -q . && grep -h '^EXPERTS 41 layers checked, wide 1' replay20e.log | grep -q . && grep -h '^SITES' replay20e.log | grep -q . || no "checks did not run in the default way"
rm -f ready20.ok; [ $ok = 1 ] && sha256sum $O/SHA256SUMS.engine > ready20.ok && echo "READY 20: ALL PASS" || echo "READY 20: NOT PASSED"
