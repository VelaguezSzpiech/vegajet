set -eu
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD
flock /tmp/vj-compile-2.lock nice -n 15 python3 /srv/dev-bulk/vj-ds41-swarm/fast_lab/fast_compile_gate.py --json --max-vgpr 40 vj_ds41_sol_chain.hip vj_ds41_sol_chain.hsaco > gate.json || { more gate.json; exit 1; }
/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump -d --mcpu=gfx906 vj_ds41_sol_chain.hsaco > isa.txt
rg 'vgpr|vmcnt0|x4_per|text|hazards|mul_u32' gate.json
