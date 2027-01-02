OC=/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objcopy; S=/tmp/claude-1000/s/199020028731/scratchpad
sec(){ $OC -O binary --only-section=$2 $1 $S/x.bin; sha256sum <$S/x.bin | cut -c1-12; }
for f in $1/*.co; do n=$(basename $f); g=$2/$n; [ -f $g ] || { echo "$n: only in new"; continue; }
 a=$(sec $f .text) b=$(sec $g .text) c=$(sec $f .rodata) d=$(sec $g .rodata); cmp -s $f $g && w=identical-file || w=file-differs
 [ $a = $b ] && t=same || t=DIFF; [ $c = $d ] && r=same || r=DIFF; echo "$n .text $t .rodata $r $w"; done
