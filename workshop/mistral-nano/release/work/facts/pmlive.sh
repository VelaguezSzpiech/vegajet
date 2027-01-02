set -eu
gpuq explain --cards 0
gpuq run --cards 0 --power-cap 175 --max-sec 50 --wait 30 --purpose nano-pmc --desc "Read MI50 hardware counters on the three requested captured stock dense groups." -- bash pm.sh >pm.log 2>&1
