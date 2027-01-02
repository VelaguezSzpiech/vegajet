set -u
export TMPDIR=$PWD
cd src
for t in "$@"; do
 srcs=''; case $t in spec_cascade) srcs='core/spec_cascade.cpp';; spec_replay) srcs='core/spec_cascade.cpp core/spec_replay.cpp core/fr_spec.cpp';; esac
 (nice -n15 clang++ -std=c++17 -I. -Iinclude -Iops/kernels -O2 -ffp-contract=off -ffunction-sections -fdata-sections -Wl,--gc-sections tests/test_$t.cpp $srcs core/suffix_trie.cpp -o ../$t && ../$t) >../$t.log 2>&1; echo "$t $?"; tail -6 ../$t.log
done
