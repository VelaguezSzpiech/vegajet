# what the next card job of this lane runs (read when the job starts). First command that hangs or dies ends the job.
O=/srv/dev-bulk/builds/hy41/attn; cd $O; M=$O/mod/n3; export PHASES=1 VJ_VRAM_KERNARG=1
run() { timeout -k 2 "$@"; rc=$?; [ $rc -lt 124 ] || { echo "ENDED BY $rc: $*"; exit 1; }; }
PART=0 run 25 ./hy41_window_probe $M/vj_hy41_window.hsaco $M/st/vj_hy41_window.hsaco
run 25 ./hy41_sparse_probe $M/vj_hy41_sparse.hsaco $M/st/vj_hy41_sparse.hsaco
SMALL=1 run 45 ./hy41_index_probe $M/vj_hy41_index.hsaco $M/st/vj_hy41_index.hsaco
export PHASES=; run 15 ./hy41_attn_time $M
