# final candidate: build once from the commit, checks on that build, full emulator set, the two faults still open
cd /srv/dev-bulk/builds/m5n/batch2/work
cmake gateb > gateb.log 2>&1 && nice -n 19 cmake --build gateb --target vj_hsaco_gate -j 6 >> gateb.log 2>&1; echo "gate tool rc=$?"
JOBS=6 nice -n 19 sh final_src/tools/m5n/build_engine.sh $PWD/t15 > t15_build.log 2>&1; echo "build rc=$?"
bad=0; for f in t15/*.co; do gateb/vj_hsaco_gate $f >> t15_gate.log 2>&1 || bad=$((bad+1)); done; echo "gate: $(grep -c 'gate PASS' t15_gate.log) passed, $bad failed"
python3 -B final_src/tests/m5n_fast_emu/poll_check.py t15/*.co
JOBS=6 nice -n 19 sh final_src/tests/m5n_fast_emu/run.sh $PWD/emu15 > emu15.log 2>&1; echo "emulator rc=$? $(grep -c 'comparisons, 0 failed' emu15.log) of $(wc -l < emu15/case.list) clean, $(grep -c '^FAIL' emu15.log) failures"
U=vj_m5n_up_wide_body.hiph
sh mut11r.sh r_row $U 'tile * 4u + VJ_UNIFORM(slot)' 'VJ_UNIFORM(slot)'
sh mut11r.sh r_groups $U 'seg_wg<MM, 16u>(up, tile - tiles,' 'seg_wg<MM, 16u>(up, tile - 1u,'
echo done
