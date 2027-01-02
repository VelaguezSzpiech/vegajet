n=$1; grep -oE "^\s+(s_load_dwordx?8?|global_load_dwordx4|scratch|buffer_\w+|v_mov_b32\S*|v_fmac_f32\S*)" $n.s | sort | uniq -c | tr -s ' \t\n' ' '; echo "valu $(grep -cE '^\s+v_' $n.s)"
