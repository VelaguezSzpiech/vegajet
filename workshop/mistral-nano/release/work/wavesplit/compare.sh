set -eu
for pair in up10:split4 up_wide:split6 out20:split3 out30:split7 five:pure0;do
 n=${pair%:*}; old=${pair#*:}
 for file in long20_$old.co ../banked/long20_vj_m5n_wave_$n.co;do
 /srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objcopy --dump-section .text=$n.$old.$(basename "$file").text "$file" "$PWD/tmp.elf"
 done
 cmp "$n.$old.long20_$old.co.text" "$n.$old.long20_vj_m5n_wave_$n.co.text" && echo "$n ISA identical"
done
