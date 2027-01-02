#!/usr/bin/env python3
import json,sys,os
from pathlib import Path
b=Path(os.environ['ROOT']);dest=b/sys.argv[1]/'results.json';data=json.loads(dest.read_text());ref=json.loads((b/'base/results.json').read_text());assert ref['version']==data['version'] and ref['dump']==data['dump']
# Only v_b changes. Its input, output and all other boundaries are bit-identical
# to the snapshots, including the gate-shifted arm. Charge that arm per rank.
anchor=json.loads((b/'early.json').read_text());assert anchor['version']==ref['version'] and anchor['dump']==ref['dump'] and anchor['pos']==100
prior=[a+d for a,d in zip(anchor['reference_us'],anchor['early_delta_us']['32'])]
for rank in range(3):
 for l in [0,2]:
  k=f'{rank}-{l}-2';assert data[k][1:]==ref[k][1:] and data[k][2]
assert 'unshifted' not in data
data['unshifted']=data['scores'];data['scores']=[prior[r]+data['unshifted'][r]-ref['scores'][r] for r in range(3)]
dest.write_text(json.dumps(data));print('%.3f'%max(data['scores']))
