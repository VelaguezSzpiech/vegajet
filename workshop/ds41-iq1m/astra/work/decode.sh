set -eu
export TMPDIR=$PWD
S=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml
printf '{global: t1_decode; local: *;};\n' >decode.map
nice -n19 gcc -O3 -march=znver1 -fPIC -shared -Wl,--version-script=decode.map,--gc-sections,-z,defs -ffunction-sections -fdata-sections -I$S/src -I$S/include ../src/tools/ram_t1_decode.c $S/src/ggml-quants.c -lm -o decode.so
