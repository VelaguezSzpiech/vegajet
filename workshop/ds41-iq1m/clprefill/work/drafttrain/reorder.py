# reorder.py: after load 2 (PLAN.md section 13). Only order and load of texts not yet recorded change, no word of them: unseen texts of the rules, settings, training papers, questions, novels, then the raw text; paper2b goes to load 5.
import json; from pathlib import Path
H=Path(__file__).parent; R=Path('/srv/dev-bulk/datasets/draft-texts/rec'); T=json.loads((H/'texts.v2.json').read_text()); L={l.split(' ',1)[0]:l for l in (H/'prompts.v2.txt').read_text().splitlines()}
done=[o for o in T if (R/(o['name']+'.drec')).exists()]; left=[o for o in T if o not in done]; assert {o['load'] for o in done}=={1,2} and [o['name'] for o in left if o['load']==2]==['paper2b']
for o in left: o['load']=5 if o['name']=='paper2b' else o['load']
rank=lambda o:(o['load'],5 if o['kind']=='raw' else 0 if o['part']=='unseen' else 1 if o['part']=='settings' else {'paper':2,'novel':4}.get(o['kind'],3)); left.sort(key=rank)
(H/'texts.json').write_text(json.dumps(done+left,indent=1,ensure_ascii=False)); (H/'prompts.txt').write_text(''.join(L[o['name']]+'\n' for o in left))
for l in (3,4,5): print(l,*[o['name'] for o in left if o['load']==l])
