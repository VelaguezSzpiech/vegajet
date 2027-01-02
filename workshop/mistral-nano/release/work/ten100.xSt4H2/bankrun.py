from pathlib import Path
src=Path('bank/tools/m5n/build_engine.sh').read_text()
start=src.index('    for name in up4')
end=src.index('    long_flag="$long_flag -mssse3"',start)
a=src[start:end].replace('for name in up4 up8 down4 down8 gridf8 gridf6 grid8 grid6 xone xpup xpdn;','for name in up4 up8 down4 down8;').replace('        flags=', '        [ "$name" = "$1" ] || continue\n        flags=',1)
a=a.replace('        flags="-DM5N_LONG_SWARM -DM5N_PACKED','        [ "$name" = "$1" ] || continue\n        flags="-DM5N_LONG_SWARM -DM5N_PACKED').replace(' -I"$src"',' -I"$src" -I"$real"').replace('"$src/tools/vj_strict_gate.py"','"$real/tools/vj_strict_gate.py"')
Path('bankmod').write_text('''set -eu
src=$PWD/bank
out=$(realpath ../n32bank)
real=$(realpath ../../src)
rocm=/srv/dev/opt/therock-7.12
export TMPDIR="$PWD"
'''+a+'''
cmpfile=$n
case "$n" in
 long20_vj_m5n_up8) cmpfile=long20_fanup;;
 long20_vj_m5n_down8) cmpfile=long20_fandown;;
esac
test -f "ship/$cmpfile.co"
objcopy -I elf64-little --dump-section .text="$out/$n.before" "ship/$cmpfile.co" "$out/$n.check"
objcopy -I elf64-little --dump-section .text="$out/$n.after" "$out/$n.co" "$out/$n.check"
cmp "$out/$n.before" "$out/$n.after" && echo "$n MATCH" || echo "$n DIFFERENT"
''')
Path('bankmods').write_text(' '.join(l.split(' in ')[1].split(';')[0] for l in a.splitlines() if l.startswith('    for name in '))+'\n')
