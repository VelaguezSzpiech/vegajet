#!/usr/bin/env python3
import json,sys
from pathlib import Path
D=Path('/srv/dev-bulk/builds/hy41/astra2/scorev2');data=json.loads((D/f'pairs-{sys.argv[1] if len(sys.argv)>1 else 3}.json').read_text());fields=['dram_b','l2_b','l1_b','alu','lds','ta'];ver='d6476e8ccf61'
def compact(items):
 r,=items;assert r['version']==ver;return [round(r['times']['stock'],8),r['publication'],*[round(r['counters'][k],4) for k in fields]]
obj=dict(version=ver,fields=fields,pairs={k:[[r,w,compact(a),compact(b)] for r,w,a,b in rows] for k,rows in data.items()})
Path('../src/tests/hy41_work_score_cases.json').write_text('{\n  "version": '+json.dumps(ver)+',\n  "fields": '+json.dumps(fields)+',\n  "pairs": {\n'+',\n'.join('    '+json.dumps(k)+': [\n'+',\n'.join('      '+json.dumps(row) for row in rows)+'\n    ]' for k,rows in obj['pairs'].items())+'\n  }\n}\n')
