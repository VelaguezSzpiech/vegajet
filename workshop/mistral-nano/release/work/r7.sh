cd /srv/dev-bulk/builds/m5n/release/src
nice taskset -c 0-5 env JOBS=4 tools/m5n/build_engine.sh ../work/r7 2>&1 | grep -E 'error|bad|built'
echo "changed files:"; for f in ../work/r7/*.co; do cmp -s $f ../work/r6/$(basename $f) || echo -n "$(basename $f) "; done; echo
python3 ../work/vgpr.py /opt/rocm-6.4.1/llvm/bin/llvm-readelf ../work/r7/*.co
O=/opt/rocm-6.4.1/llvm/bin/llvm-objdump; for f in ../work/r7/*.co; do n=$($O -d $f | grep -cE '\sflat_(load|store)'); [ $n = 0 ] || echo "$f flat $n"; done
g=../work/gate; mkdir -p $g; grep -n 'hsaco_gate' CMakeLists.txt tools/CMakeLists.txt 2>/dev/null | head -5
echo R5 DONE
