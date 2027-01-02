"""Prebuilt structural trials. No ordering variants or handoff without paired credit."""
from score8 import score,SCORER,card,Path,sys,root
import contextlib,datetime
ledger=Path('CLIMB.tsv');version=card.VERSION

def run(arm):
    with open('score8-'+arm.replace('/','-')+'.log','w') as err,contextlib.redirect_stderr(err):
        x=score(arm)
    print(arm,x,SCORER,flush=True)
    return x

run('eng19')
base=run('eng24')
(root/'calibration').write_text(str(base))
if len(sys.argv)<2:sys.exit(0)
history=[line.split('\t') for line in ledger.read_text().splitlines()[1:] if line.endswith('\t'+version)]
tag='v2-'+SCORER+':'
seen={r[1] for r in history}
best=min([base]+[float(r[3]) for r in history if r[1].startswith(tag) and r[5]=='yes'])
for arm in ['eng24']+sys.argv[1:]:
    if tag+arm in seen:continue
    try:
        x=base if arm=='eng24' else run(arm)
        keep=arm=='eng24' or x<best-.0005;best=min(x,best)
        value=f'{x:.3f}';bits='equal'
    except AssertionError as e:
        if 'bits differ' not in str(e):raise
        value='NA';bits='differ';keep=False
    description={'role6':'one complete role per group','eng24':'production v53 plus unchanged down','downsl384':'two down blocks per group','g6':'complete gate/up in local memory','g3':'three chunks share one table','g2':'two chunks share one table'}[arm.split('/')[0]]
    with ledger.open('a') as h:print(datetime.datetime.now().strftime('%m-%d %H:%M:%S'),tag+arm,description,value,bits,'yes' if keep else 'no',version,sep='\t',file=h)
    seen.add(tag+arm)
