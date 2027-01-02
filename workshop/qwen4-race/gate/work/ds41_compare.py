"""DS41 and Nano answers of this copy against the shared one (read only), without the lists of sealed files."""
import json, pathlib, subprocess, sys
NEW, OLD = pathlib.Path(__file__).resolve().parents[1]/'math_engine', pathlib.Path('/srv/dev-bulk/vj-ds41-swarm/math_engine')
files = sorted(p for d in ('examples', 'proposal_templates', 'radical_examples') for p in (OLD/d).glob('*.json'))
D = ['--hw', '3x_mi50_gfx906', '--model', 'ds41_giga_fitq_tp3']
jobs = [['schema'], ['inspect', *D], ['what-if', *D, '--workload', 'prose64', '--delta-ms', '-2', '--accepted', '3', '--target-tok-s', '100']]
jobs += [['prove', *D, '--proposal', str(p)] for p in files] + [['compose', *map(str, files)], ['compose', *map(str, files[:2])]]
jobs += [['compose', str(a), str(b)] for a in files for b in files if a < b]
jobs += [['offload', '--model', m] for m in ('ds41_giga_fitq_tp3', 'nemochonk_nano_tp3')]
bad = 0
for j in jobs:
    out = []
    for root in (OLD, NEW):
        p = subprocess.run([sys.executable, '-B', 'cli/vj_math_cli.py', *j], cwd=root, capture_output=True, text=True)
        try:
            d = json.loads(p.stdout)
            d.pop('spec_hashes', None), d.pop('silicon_forecast', None)  # new sealed files; field of the merged learning copy
            out.append((p.returncode, json.dumps(d)))
        except ValueError:
            out.append((p.returncode, p.stdout))
    if out[0] != out[1]:
        bad += 1
        print('DIFFERENT', j, out[0][0], out[1][0])
print(len(jobs), 'answers compared,', bad, 'different')
