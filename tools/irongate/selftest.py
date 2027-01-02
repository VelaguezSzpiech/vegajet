#!/usr/bin/env python3
"""selftest.py [--all]: proves that this copy of the simulator works on this computer. No GPU, no ROCm.
1. builds the two libraries with g++  2. checks instruction values against numpy  3. replays recorded launches and compares the
forecast with the time MEASURED on an MI50. --all uses IRONGATE_DATA (the full trace set of the GitHub release)."""
import lzma, math, os, shutil, subprocess, sys, time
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


def oracle_checks(result, minimum):
    lines = result.stdout.splitlines()
    passed = sum(s.startswith('PASS ') for s in lines)
    ok = (result.returncode == 0 and passed >= minimum and lines[-1:] == ['ALL PASS']
          and not any(s.startswith('FAIL') for s in lines))
    return passed, ok


def corpus_ok(rows, full):
    # These are floors from the published release. A shrinking manifest must
    # not let a nearly empty suite certify itself as the 64-/322-case corpus.
    return (len(rows) >= (322 if full else 64)
            and len({c[0] for c in rows}) == len(rows)
            and sum(c[1] != 'op' for c in rows) >= 59
            and all(math.isfinite(c[2]) and c[2] > 0 for c in rows))


def main():
    t, bad = time.time(), 0
    import record
    record.build_fake()
    for f, minimum in (('test_values.py', 44), ('test_barrier_early.py', 2)):
        r = subprocess.run([sys.executable, f'{H}/tests/{f}'], capture_output=True, text=True)
        n, ok = oracle_checks(r, minimum)
        print(f'{"PASS" if ok else "FAIL"} {f}: {n} checks', flush=True)
        if not ok:
            bad += 1
            print(r.stdout[-2000:], r.stderr[-2000:])
    if '--all' not in sys.argv:
        unpack()
        # The default command certifies the bundled corpus, irrespective of an
        # optional release set in the caller's environment.
        os.environ['IRONGATE_DATA'] = f'{H}/data'
    elif not os.environ.get('IRONGATE_DATA'):
        sys.exit('FAIL --all needs IRONGATE_DATA pointing to the release set')
    import cases, judge_model
    expected = cases.load(strict=True)
    if not corpus_ok(expected, '--all' in sys.argv):
        sys.exit('FAIL incomplete/invalid measured corpus')
    cs, y = judge_model.table([{}], expected, int(os.environ.get('SIM_WORKERS', min(4, os.cpu_count() or 1))))
    if len(cs) != len(expected):
        sys.exit('FAIL incomplete forecast corpus')
    if not cs:
        sys.exit('FAIL no measured cases found')
    print(f'{"kernel":46}{"measured":>10}{"forecast":>10}{"error":>8}')
    err = []
    for c, (us,) in zip(cs, y):
        e = 100*(us/c[2]-1)
        if c[1] != 'op':
            err.append(abs(e))
        print(f'{c[0][:45]:46}{c[2]:10.2f}{us:10.2f}{e:+7.1f}%')
    if not err:
        sys.exit('FAIL no whole kernels replayed')
    mean, worst = sum(err)/len(err), max(err)
    ok = mean <= LIMIT_MEAN and worst <= LIMIT_WORST
    bad += not ok
    print(f'{"PASS" if ok else "FAIL"} {len(err)} whole kernels: mean error {mean:.1f} %, worst {worst:.1f} % (limits {LIMIT_MEAN:.0f} and {LIMIT_WORST:.0f})')
    print(f'{"ALL PASS" if not bad else "FAILED"} in {time.time()-t:.0f} s')
    sys.exit(bad > 0)


if __name__ == '__main__':
    main()
