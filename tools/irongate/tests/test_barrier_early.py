"""test_barrier_early.py: a wave that ends early must wake the rest of its group already parked at a barrier.
Set SIM_DIR to test another simulator copy (default: the parent of this tests folder)."""
import os, struct, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
SIM = os.environ.get('SIM_DIR', os.path.dirname(H))
sys.path.insert(0, SIM)
os.environ['SIM_NOPAUSE'] = '1'
import card, isa
# A fresh checkout's mtimes do not identify stale checked-in fixtures. CI also
# compiles and verifies source in a separate step, passing that exact object here.
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--code-object', default=f'{H}/barrier_early.hsaco')
code = isa.Code(parser.parse_args().code_object)
O = 0x100000200000
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print('PASS' if ok else 'FAIL', name)


def run(mode):
    o = np.zeros(192, np.uint32)
    r = card.launch(code, 'barrier_early', struct.pack('<QIIII', O, mode, 2000, 2000, 12000), (1, 1, 1), (192, 1, 1),
                    [(O, o.view(np.uint8))], dry=False, threads=1)
    return r['us'], o


t0, o0 = run(0)
t1, o1 = run(1)
print(f'exit_before_park {t0:.3f} us, exit_after_park {t1:.3f} us')
check('all three waves wrote their results', np.all(o0 != 0) and np.all(o1 != 0))
# With the fix, the post-barrier loop is timed in both modes; without it, mode 1 drops the epilogue.
check(f'early exit after parking keeps the epilogue ({t1:.3f} >= 0.6 * {t0:.3f})', t1 >= 0.6 * t0)
print('ALL PASS' if not bad else f'{bad} FAIL')
sys.exit(bad > 0)
