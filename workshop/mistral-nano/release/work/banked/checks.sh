set -eu
src=$(realpath ../../src)
export TMPDIR="$PWD"
for name in interleave lane_tiles wide_sched retained retained_cow session_disk heat; do
  flags=
  case $name in interleave|lane_tiles|wide_sched) flags="-DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30";; esac
  g++ -O1 -std=c++20 -I"$src" -I"$src/ops/kernels/m5n" $flags "$src/tests/test_m5n_$name.cpp" -o "$name" -lcrypto -pthread
  if [ "$name" = retained ]; then ./retained ../wave/freq64.ids; else ./$name; fi
done
python3 -B "$src/tests/test_m5n_nano.py"
