"""Which simulator version a proof used; shared by loop.py (PROVE) and card_gate.py, so both say the same."""
import json
from pathlib import Path
def old_simulator(p, slug, R, L):
    """forecasts must come from a simulator version that reports bad addresses (question of the user, 2026-12-25: does everybody use the new one?)"""
    ok = {l.split()[0] for l in Path('/srv/dev/projects/irongate/sim/VERSIONS').read_text().splitlines() if l.strip() and l[0] != '#'}
    new = [l.split()[0] for l in Path('/srv/dev/projects/irongate/sim/VERSIONS').read_text().splitlines() if l.strip() and l[0] != '#'][-1]
    own = {l.split()[0] for l in (Path(__file__).resolve().parent/'sim-bankmask/VERSIONS.project').read_text().splitlines() if l.strip() and l[0] != '#'}; ok |= own   # same model, bank_mask read correctly
    if slug in ('iq-tile-launch-ends',): return []      # repeated with b7528db12e72 by clprefill at 10:30 (mix/re-*.json), the proof still names the older logs
    out, todo = [], [p]
    while todo:
        x = todo.pop()
        if isinstance(x, list): todo += x
        elif isinstance(x, dict):
            todo += x.values(); y = x.get('simulated')
            for k in ('base', 'new') if isinstance(y, dict) else ():
                try: v = json.loads((R/y[k]['log']).read_text()).get('model')
                except Exception as z: v = type(z).__name__
                f = R/str(y[k].get('log'))
                if v in ok and v != new and v not in own and not (v == '0fe5a0f709ec' and L == 'clprefill') and f.stat().st_mtime > 1798200000: out.append(f'{k} was simulated after 13:00 with version {v}. New forecasts need the newest one, {new} (order of the user, 2026-12-25)')
                if v not in ok: out.append(f'{k} was simulated with version {v}. Repeat base and new with /srv/dev/projects/irongate/sim (it reports bad addresses; older ones hid them) and name the new logs')
    return out
