#!/bin/bash
# build.sh STEP...   test objects only, in the evidence folder; nothing in the run folder is changed. Small garbage collector heap, so that light.sh is enough.
set -e; O=/srv/dev-bulk/builds/hy41/core; X=$O/acc1-evidence; S=/srv/dev/projects/hy41-flash/core; cd $S/src; export TMPDIR=$O
F="-std=c++20 --param ggc-min-expand=15 --param ggc-min-heapsize=180000 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
A="-O1 -g1 -w -fsanitize=address -fsanitize-address-use-after-scope"
for s in "$@"; do case $s in
guard) g++ -std=c++20 -O1 -g -fsanitize=address,undefined -Wall -Wextra -I. tests/test_hy41_upload_guard.cpp -o $X/tg && $X/tg;;
new) g++ $F -O2 -Wall -Wextra -c tools/hy41_engine.cpp -o $X/new.o;;
bug) sed 's/seed_fill = \[&, tiles, fill_rep\]/seed_fill = [\&]/' tools/hy41_engine.cpp > $X/bug_guard.cpp; ! cmp -s $X/bug_guard.cpp tools/hy41_engine.cpp   # the mistake again, with the new check
    g++ $F -O2 -w -c $X/bug_guard.cpp -o $X/bug_guard.o;;
oldasan) git show 84d0e004:tools/hy41_engine.cpp > $X/old.cpp; g++ $F $A -c $X/old.cpp -o $X/old_asan.o;;
newasan) g++ $F $A -c tools/hy41_engine.cpp -o $X/new_asan.o;;
esac; echo "$s built"; done
