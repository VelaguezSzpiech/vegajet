#!/bin/bash
# links the probe (runtime objects are built once, see NOTES.md)
cd /srv/dev/projects/ds41-iq1m/clstate/work/probe; S=../../src; export TMPDIR=$PWD/../tmp
nice g++ -O2 ${1:-stp}.cpp -std=c++20 -I$S -I$S/include -I$PWD/gen gate.o kfd_*.o x_*.o -o ${1:-stp} -lpthread -ldl 2>&1 | grep -E "error|undefined" | sed 's/.*undefined/undefined/' | sort -u | head
