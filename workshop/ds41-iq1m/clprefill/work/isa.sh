#!/bin/bash
f=${2:-mod}/$1.hsaco; /opt/rocm-6.4.1/lib/llvm/bin/llvm-objdump -d --mcpu=gfx906 $f > tmp/$1.s
awk '/^\t/{print $1}' tmp/$1.s | sort | uniq -c | sort -rn | head -${3:-28} | awk '{printf "%s:%s ",$2,$1}END{print ""}'
