from pathlib import Path
from statistics import median
import csv,collections
loc=Path(__file__).parent
rows={}
for p in sorted((loc/'results').glob('*/*/*counter_collection.csv')):
    arm,case=p.parts[-3:-1]
    obs=collections.defaultdict(dict)
    for r in csv.DictReader(p.open()):
        obs[(r['Kernel_Name'],r['Dispatch_Id'])][r['Counter_Name']]=float(r['Counter_Value'])
    parts=collections.defaultdict(list)
    for (kernel,did),counts in obs.items():parts[kernel].append(counts)
    for kernel,values in parts.items():
        rows[arm,case,kernel]=[round(median([z[k] for z in values])) for k in ['SQ_WAVES','SQ_INSTS_VMEM_RD','SQ_INSTS_VALU','SQ_INSTS_LDS','TCC_HIT','TCC_MISS','GRBM_COUNT']]
with (loc/'counters.tsv').open('w') as f:
    print('run case kernel waves vmem_read valu lds tcc_hit tcc_miss grbm'.replace(' ','\t'),file=f)
    for k,v in sorted(rows.items()):print(*k,*v,sep='\t',file=f)
