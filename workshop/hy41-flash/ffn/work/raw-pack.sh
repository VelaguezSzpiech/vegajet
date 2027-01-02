# raw-pack.sh   code lists of @mix and @next
O=/srv/dev-bulk/builds/hy41/ffn/raw; cd /srv/dev/projects/hy41-flash/ffn/raw; B=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines
for a in mix next; do $O/arm_list $B@$a > $O/l-$a; python3 tools/hy41_icache.py $O/run/mod $O/l-$a --emit $O/run/raw-$a.txt > $O/ic-$a.log
{ echo "PACK vj_hy41_copy 4 vj_hy41_begin"; grep -v "^PACK vj_hy41_split_first2\|^PACK vj_hy41_split_pick2\|^PACK vj_hy41_copy" $O/run/raw-$a.txt; echo "PACK vj_hy41_split_first2 612 vj_hy41_split_pick2"; echo "PACK vj_hy41_split_pick2 8 -"; } > $O/run/pack-$a.txt; done
diff <(sort $O/run/pack-mix.txt) <(sort /srv/dev-bulk/builds/hy41/draft2/eng10/pack-gu64-mix.txt) && echo "@mix list = eng10"; grep "in4" $O/run/pack-next.txt
