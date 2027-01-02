#!/bin/bash
set -euo pipefail
source env.sh
extract(){ awk '/^    void launch\(Rank& s, const FastSet& t\)/{go=1} go && /^        if \(t.packed\) \{/{inside=1} inside{print} inside && /^        }$/{exit}' "$1"; }
extract "$P/tools/m5n/vj_m5n_engine.cpp" >tmp/stock.inc
extract tools/m5n/vj_m5n_engine.cpp >tmp/staged.inc
build g++ -std=c++20 -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie "${flags[@]}" dispatch.cpp -o obj/dispatch
obj/dispatch
