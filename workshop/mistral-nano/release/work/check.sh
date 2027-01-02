set -u; cd /srv/dev-bulk/builds/m5n/release/src
nice taskset -c 0-5 env JOBS=4 tools/m5n/build_engine.sh ../work/r1 2>&1 | grep -E 'error|bad|built'
n=0; for f in ../work/r1/*.co; do ../../batch2/work/gateb/vj_hsaco_gate $f 2>&1 | grep -q 'gate PASS' && n=$((n+1)) || echo GATE FAIL $f; done; echo "gate: $n of $(ls ../work/r1/*.co | wc -l)"
for f in ../work/r1/*.co; do b=$(basename $f); cmp -s $f ../../promptcache/work/c5/$b || echo "differs from c5: $b"; done
CX="/srv/dev/opt/therock-7.12/lib/llvm/bin/clang++ -std=c++20 -O1 -g -fsanitize=address,undefined -Wall -I."
for t in prompt_cache serve lanes request; do nice taskset -c 0-5 $CX tests/test_m5n_$t.cpp -o ../work/t_$t 2>&1 | grep error; timeout 300 nice ../work/t_$t 2>&1 | tail -1; done
rm -rf ../../promptcache/work/r1; ln -s ../../release/work/r1 ../../promptcache/work/r1
echo CHECK DONE
