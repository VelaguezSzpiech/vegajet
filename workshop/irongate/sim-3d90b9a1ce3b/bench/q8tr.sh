cd /srv/dev/projects/hy41-flash/q8/work; . ./arms.sh; export HY41_BASE=/srv/dev-bulk/builds/hy41/kexp/hs/base/vj_kfd_base.hsaco VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1
S=/tmp/claude-1000/s/004247853335/scratchpad
export SIM_TRACES=/srv/dev-bulk/irongate/traces/q8 SIM_WORKERS=10
exec python3 /srv/dev/projects/irongate/sim/record.py --exec 100000 --out $S/q8.jsonl -- /srv/dev-bulk/builds/hy41/q8/bin/hy41_q8s_probe7 --gpu "$ARMS" > $S/q8.out 2>&1
