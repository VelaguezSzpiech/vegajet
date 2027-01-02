from pathlib import Path
import subprocess as sp, os, sys, concurrent.futures
B=Path(__file__).resolve().parent
S=B.parent/'source'
os.chdir(S)
os.environ.update(TMPDIR=str(B),HOME=str(B),XDG_CACHE_HOME=str(B),UBSAN_OPTIONS='halt_on_error=1',ASAN_OPTIONS='halt_on_error=1:detect_stack_use_after_return=0')
with (B/'hy41_m12_down_ref.inc').open('w') as f:sp.run(['python3','-B','tests/hy41_m12_down_ref.py'],stdout=f,check=True)
flags=['g++','-std=c++20','-O2','-march=native','-ffp-contract=off','-fno-strict-aliasing','-DHY41_EMU','-fsanitize=address,undefined','-fno-sanitize-recover=all','-I.',f'-I{B}']
def test(fmt):
    g,u,d=fmt; exe=B/f'test_{g}_{u}_{d}'
    cmd=flags+[f'-DGF={g}',f'-DUF={u}',f'-DDF={d}','tests/test_hy41_moe_m12.cpp','-o',str(exe)]
    with exe.with_suffix('.log').open('w') as f:
        print(*cmd,file=f,flush=True)
        for c in [cmd,[str(exe)]]:
            if sp.call(c,stdout=f,stderr=f):print(fmt,'failed',flush=True);return False
    assert 'differing_bits=0' in exe.with_suffix('.log').read_text();print(fmt,'PASS',flush=True);return True
fmts=[(16,16,18),(18,18,21),(21,21,23),(22,22,21),(22,18,18),(23,23,23),(22,22,18),(22,18,21)]
if len(sys.argv)>1: fmts=[f for f in fmts if '_'.join(map(str,f)) in sys.argv[1:]]
with concurrent.futures.ThreadPoolExecutor(6) as pool:sys.exit(not all(list(pool.map(test,fmts))))
