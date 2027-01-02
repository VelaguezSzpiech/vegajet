cd /srv/dev/projects/ds41-iq1m/clstate/src; export TMPDIR=$PWD/../work/tmp
/opt/rocm-6.4.1/lib/llvm/bin/clang++ -x c++ -std=c++17 -O1 -g -mfma -ffp-contract=off -Itests/simt -I. -Iinclude tests/test_iq_state_m6.cpp -o ../work/b/ts 2>&1 | grep -E "error|undefined" -A3 | head -40; time ../work/b/ts | head -30
