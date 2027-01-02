"""Re-anchor the RAM model to observed per-card allocations in this campaign."""
import csv,re
from pathlib import Path
r=Path('results')
table=list(csv.DictReader(open(r/'memory/screen.csv')))
def arena(src):
    return [int(x) for x in re.findall(r'ROOM card \d+: (\d+) bytes taken of the arena',src.read_text())]
small=arena(r/'262144-stock.server')
large=arena(r/'1048576-overlay.server')
for c,q,anchor in [(262144,'Q8',small),(1048576,'Q5',large)]:
    one=[a for a in table if a['context']==str(c) and a['kv']==q and a['slots']=='1']
    assert len(one)==len(anchor)==3
    for a in one:
        print(c,a['rank'],'arena delta against screen MiB',(anchor[int(a['rank'])]-int(a['need_B']))/2**20)
    for count in (1,2,4,8):
        private=int(one[0]['private_B'])
        size=int(one[0]['packed_B'])
        pools=c//4-512
        rec=2376 if q=='Q8' else 1608
        stripe=12*((((pools+95)//96)*32*rec+255)//256)*256
        budget=(30772-200)*2**20
        gap=budget-max(anchor)-(count-1)*private
        print(c,q,count,'replicated',round(gap/2**20,2),'striped',round((gap+(size-stripe)*count)/2**20,2))
