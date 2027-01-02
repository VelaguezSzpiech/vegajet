#!/bin/bash
# link iq3.bin from spec5.o; never replaces a running binary's file in place
W=/srv/dev/projects/ds41-iq1m/cldraft/work; O=$W/../../main/work/step/ov_26c75802/obj
g++ -o $W/iq3.new $(ls $O/*.o | grep -v "iq_prefill_decode\|hsaco_gate") $W/hsaco_gate.o $W/spec5.o $W/manifest.o -fopenmp -lpthread -ldl && mv $W/iq3.new $W/iq3.bin && ls -la --time-style=+%T $W/iq3.bin
