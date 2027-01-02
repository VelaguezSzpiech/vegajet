#!/usr/bin/env python3
"""selftest.py [--all]: proves that this copy of the simulator works on this computer. No GPU, no ROCm.
1. builds the two libraries with g++  2. checks instruction values against numpy  3. replays recorded launches and compares the
forecast with the time MEASURED on an MI50. --all uses IRONGATE_DATA (the full trace set of the GitHub release)."""
import lzma, os, shutil, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('SIM_NOPAUSE', '1')
sys.path.insert(0, H)
LIMIT_MEAN, LIMIT_WORST = 12.0, 45.0      # per cent, whole kernels; the recorded accuracy is in MODEL.md


def unpack():
    d = f'{H}/data/traces'
    os.makedirs(d, exist_ok=True)
    shutil.copy(f'{H}/cases/cases.tsv', f'{H}/data/cases.tsv')
    for f in os.listdir(f'{H}/cases'):
        if f.endswith('.xz'):
            out = f'{d}/'+f[:-3].replace('__', '/', 1)
            if not os.path.exists(out):
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with lzma.open(f'{H}/cases/{f}') as i, open(out+'.new', 'wb') as o:
                    shutil.copyfileobj(i, o)
                os.replace(out+'.new', out)


def main():
    t, bad = time.time(), 0
    import record
    record.build_fake()
    for f in ('test_values.py', 'test_barrier_early.py'):
        r = subprocess.run([sys.executable, f'{H}/tests/{f}'], capture_output=True, text=True)
        n = r.stdout.count('PASS')
        print(f'{"PASS" if r.returncode == 0 else "FAIL"} {f}: {n} checks', flush=True)
        if r.returncode:
            bad += 1
            print(r.stdout[-2000:], r.stderr[-2000:])
    if '--all' not in sys.argv:
        unpack()
    import cases, judge_model
    cs, y = judge_model.table([{}], cases.load(), int(os.environ.get('SIM_WORKERS', min(4, os.cpu_count() or 1))))
    if not cs:
        sys.exit('FAIL no measured cases found')
    print(f'{"kernel":46}{"measured":>10}{"forecast":>10}{"error":>8}')
    err = []
    for c, (us,) in zip(cs, y):
        e = 100*(us/c[2]-1)
        if c[1] != 'op':
            err.append(abs(e))
        print(f'{c[0][:45]:46}{c[2]:10.2f}{us:10.2f}{e:+7.1f}%')
    mean, worst = sum(err)/len(err), max(err)
    ok = mean <= LIMIT_MEAN and worst <= LIMIT_WORST
    bad += not ok
    print(f'{"PASS" if ok else "FAIL"} {len(err)} whole kernels: mean error {mean:.1f} %, worst {worst:.1f} % (limits {LIMIT_MEAN:.0f} and {LIMIT_WORST:.0f})')
    print(f'{"ALL PASS" if not bad else "FAILED"} in {time.time()-t:.0f} s')
    sys.exit(bad > 0)


if __name__ == '__main__':
    main()
