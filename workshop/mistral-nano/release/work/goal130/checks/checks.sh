set -eu
src=$S
export TMPDIR="$PWD"
for name in interleave lane_tiles wide_sched retained retained_cow session_disk heat; do
  flags=
  case $name in interleave|lane_tiles|wide_sched) flags="-DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30";; esac
  sed "s/depth <= 3/depth <= 2/" "$src/tests/test_m5n_$name.cpp" > "source_$name.cpp"
  g++ -O1 -std=c++20 -I"$src/tests" -I"$src" -I"$src/ops/kernels/m5n" $flags "/proc/self/cwd/source_$name.cpp" -o "$name" -lcrypto -pthread
  if [ "$name" = retained ]; then ./retained $B/../wave/freq64.ids; else ./$name; fi
done
python3 -B "$src/tests/test_m5n_nano.py"
