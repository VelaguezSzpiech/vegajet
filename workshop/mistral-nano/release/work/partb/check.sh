set -eu
src=$(realpath ../../src)
export TMPDIR="$PWD" OMP_NUM_THREADS=1
for t in session_disk retained retained_cow;do
  g++ -std=c++20 -O1 -Wall -Wextra -Werror -I"$src" "$src/tests/test_m5n_$t.cpp" -o "$t" -pthread -lcrypto
  ./"$t" ../wave/freq64.ids
done
