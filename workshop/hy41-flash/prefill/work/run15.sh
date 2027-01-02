#!/bin/bash
# engine_v15: modules from source, build, dry runs, replays of its card jobs, layer check refused with foreign limits
cd /srv/dev/projects/hy41-flash/prefill/work; export LANE=heavy EXPECT=replay; O=/srv/dev-bulk/builds/hy41/prefill/engine_v15; mkdir -p $O
./build_engine15.sh mod engine > build15.log 2>&1 || { echo "build failed"; grep -E 'error|MODCHECK' build15.log | cut -c1-300; exit 1; }; grep MODCHECK build15.log
SIZES="64 128" ./build_engine15.sh dry dryarms > dry15.log 2>&1; echo "dry PASS: $(grep -c 'DRY PASS' dry15.log) of $(grep -c '^== dry' dry15.log)"; grep -E 'FATAL|refused|REFUSED' dry15.log | head -5
f='^(rc|==|FATAL|LIMITS|AGAINST .*passes|JUDGE   the last|JUDGE [a-z]* way [a-z]* rows [0-9]*: |QUEUE card 0|CHECK (launches|card)|CHECK odd|LOCAL [a-z]* rows|ARM .*(caches|FAIL)|MEASURED|card 0: arena|/srv.*Killed)'
REPLAYS=$'128 arms --arm-list whole,sites_v1\n128 arms --arm-list whole,sites_v1,values\n128 arms --arm-list whole,tiles16,savings\n64 de\n64 de --values\n128 tool --values' ./build_engine15.sh replay > replay15.log 2>&1; grep -E "$f" replay15.log | cut -c1-190
rm -rf $O/mod_x; cp -r $O/mod $O/mod_x; h=$(grep '^vj_hy41_prefill_attn' $O/mod_x/SOURCES.tsv | cut -f2); sed -i "s/$h/0${h:1:62}1/" $O/mod_x/SOURCES.tsv; . ./engine_args15.sh; BUDGET=100 engine_args 64 de $O/dump-dry; for i in "${!A[@]}"; do [ "${A[$i]}" != $O/mod ] || A[$i]=$O/mod_x; done; $O/hy41_prefill_engine --dry "${A[@]}" 2>&1 | grep -E 'REFUSED|PASS' | cut -c1-200; rm -rf $O/mod_x
