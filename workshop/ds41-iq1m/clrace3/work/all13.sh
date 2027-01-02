#!/bin/bash
# all13.sh   build c13 and all its CPU tests, from the tree as it is now
cd /srv/dev/projects/ds41-iq1m/clrace3/work; bash cpu_kernels13.sh > cpu_kernels13.log 2>&1; cp tmp/test_spec_long b/c13/; ./run_cpu_c13.sh > cpu_c13.log 2>&1; echo ALLDONE >> cpu_c13.log
