"""What kinds of change were faster on the cards, over all our engines (catalogs/OUTCOMES.json, written by tools/build_outcomes.py).
  python3 -m engine.outcomes          table per kind
  python3 -m engine.outcomes test     every engine judged only by what the other engines showed; and every case by all others
gain = 1 - after/before of the kernel or step that was changed. 'faster' means more than 1 percent."""
import json
import statistics
import sys
from pathlib import Path

FILE = Path(__file__).resolve().parents[1]/'catalogs/OUTCOMES.json'
NOISE, ENOUGH = .01, 3
KINDS = {'parallelize': 'one thread, one group or one pass per row becomes parallel', 'compute_once': 'a value is computed once instead of per group, row or layer',
         'share_read': 'several outputs, rows or experts share one read', 'look_ahead': 'reads requested earlier, deeper pipeline, prefetch',
         'instruction_cut': 'same reads and launches, fewer or cheaper instructions, other tables', 'grid_waves': 'other number of groups or waves',
         'fewer_waves': 'below about 240 waves on a streaming kernel', 'fuse_dependent': 'launches become one, a group waits for another inside',
         'fuse_independent': 'launches that need nothing from each other share one', 'overlap': 'two things at the same time, second queue, early sends',
         'placement': 'code, arguments or packets in card memory', 'split': 'work divided into more passes or pieces', 'one_pass': 'several passes become one',
         'fewer_barriers': 'fewer barriers in a kernel', 'less_work': 'fewer bytes read or sent, fewer weights'}


def load(path=FILE):
    return json.loads(Path(path).read_text())


def gain(o):
    return 1-o['after']/o['before']


def engine(o):
    return 'ds41' if o['model'].startswith('ds41') else o['model']


def stats(kind, data):
    x = sorted(gain(o) for o in data if o['kind'] == kind)
    if len(x) < ENOUGH:
        return None
    return dict(n=len(x), faster=sum(v > NOISE for v in x), slower=sum(v < -NOISE for v in x), median=statistics.median(x), low=x[0], high=x[-1])


def verdict(kind, data):
    """'yes': usually faster; 'no': usually not; 'open': no rule, only a measurement decides; None: too few cases."""
    s = stats(kind, data)
    if s is None:
        return None
    if s['faster'] >= .75*s['n']:
        return 'yes'
    return 'no' if s['faster'] <= .35*s['n'] else 'open'


def weight(kind, data):
    """(factor for a claim without an own measurement, reason)."""
    x = [gain(o) for o in data if o['kind'] == kind]
    n, f = len(x), sum(v > NOISE for v in x)
    v = verdict(kind, data)
    w = 1.0 if v == 'yes' else 0.0 if v == 'no' or not f else f/n
    return w, f'was faster in {f} of {n} cases on our engines' + ('' if v == 'yes' else ': only an own card measurement decides')


def test(data, others_only):
    count = {}
    for i, o in enumerate(data):
        rest = [p for j, p in enumerate(data) if (engine(p) != engine(o) if others_only else j != i)]
        k = verdict(o['kind'], rest) or 'too few'
        a = count.setdefault(k, [0, 0])
        a[0] += 1
        a[1] += gain(o) > NOISE
    return count


def main(a):
    d = load()
    if a[:1] == ['test']:
        for name, flag in (('judged by the other engines only', True), ('judged by all other cases', False)):
            c = test(d, flag)
            y, n = c.get('yes', [0, 0]), c.get('no', [0, 0])
            print(f'{name}: {len(d)} cases, decided {y[0]+n[0]}, right {y[1]+n[0]-n[1]}')
            for k, (m, f) in sorted(c.items()):
                print(f'   {k:8} {m:3} cases, {f:3} were faster')
        return 0
    for k in sorted(KINDS, key=lambda k: -(stats(k, d) or {'median': -9})['median']):
        s = stats(k, d)
        print(f'{k:17}' + (f'{verdict(k, d):5} faster {s["faster"]:2} of {s["n"]:2}, slower {s["slower"]}, median {100*s["median"]:+.0f} %, range {100*s["low"]:+.0f} .. {100*s["high"]:+.0f} %' if s else 'too few cases') + f'   {KINDS[k]}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
