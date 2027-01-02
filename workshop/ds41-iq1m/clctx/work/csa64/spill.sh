#!/bin/bash
# spill.sh FILE.s KERNEL : line numbers of scratch accesses, and the loops
awk "/<$2>:/{p=1;next} /^[0-9a-f]+ </{p=0} p" $1 > ../tmp/sp.s; grep -n "buffer_store_dword\|buffer_load_dword" ../tmp/sp.s | awk '{print $1,$2,$3,$NF}' | sed 's#//.*##' | cut -c1-60 | paste -sd'|' | fold -w 400; wc -l ../tmp/sp.s
