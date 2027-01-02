# dmod.py OUT   module vj_hy41_prefill_dense of the worktree with the recipe of prefill/work/modcheck.py (its main runs on import: 'hash' only prints)
import sys; sys.dont_write_bytecode=True; sys.path.insert(0,'/srv/dev/projects/hy41-flash/prefill/work'); S='/srv/dev-bulk/builds/hy41/split9/pw'; out=sys.argv[1]
sys.argv=['modcheck.py','hash',S,'vj_hy41_prefill_gemm']; import modcheck as m; D='vj_hy41_prefill_dense'; m.MODULES[D]=(m.ROCM,m.FAST); m.compile(S,D,out); print(m.source(S,D))
