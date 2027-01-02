#!/bin/bash
# loads.sh ISA KERNEL: runs of loads between two waits, in order (one trip to the memory each)
awk -v k="$2" '/^[0-9a-f]+ </{f=index($0,"<"k">")>0} f' $1 | awk '/global_load/{n++; next} /s_waitcnt vmcnt\(/{if(n){printf "%d ",n; n=0} next} /s_barrier/{printf "| "} /s_endpgm/{printf "END "}'; echo
