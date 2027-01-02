f=$(ls o/$1*gfx906*.s); awk '/^tab_gu_iq1s_k16:/{p=1} /^tab_sum/{p=0} p' $f | grep -v "^\s*;" > o/x.s; wc -l o/x.s
