cd /srv/dev/projects/hy41-flash/attn/work; ./build.sh window 2>&1 | grep -E 'error|of [0-9]+,' | sort -u; taskset -c 16-31 ./emu_all.sh window
