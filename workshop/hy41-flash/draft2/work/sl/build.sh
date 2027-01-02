cd /srv/dev-bulk/builds/hy41/draft2/w4; r=0
for n in vj_hy41_gu_s64_23 vj_hy41_gu_s64_sl_{23,21,22,16,18,22_18} vj_hy41_down_sl_{23,21,18} vj_hy41_down_sl384_{23,21,18}; do OUT=/srv/dev-bulk/builds/hy41/draft2/sl ONLY=$n timeout 300 /srv/dev/projects/hy41-flash/heavy.sh tools/hy41_ffn_build.sh kernels 2>&1 | grep -E "error|^vj_hy|vgpr_count" | cut -c1-330 || r=1; done; echo rc=$r
