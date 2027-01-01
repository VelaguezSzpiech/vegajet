# Read two 30:0prof traces of the same benchmark: fixed then old.
import collections,re,sys
from pathlib import Path
logs=Path(sys.argv[1]).read_text().split('TRACE case=30x1 ')[1:]
for i,t in enumerate(logs):
 sums=collections.defaultdict(float)
 per=collections.defaultdict(float)
 for layer,stage,name,card,us in re.findall(r'MRI layer=(\d+) part=(\w+):(\w+) card=(\d) us=([\d.]+).*?case=30x1',t):
    if int(layer)%4!=3 or int(layer)>=40: continue
    if stage=='full':
        if 'values' in name: part='values'
        elif 'scores' in name or 'attn_weights' in name: part='scores'
        elif 'scan_share' in name: part='share'
        elif 'index_plane' in name or 'blocks_' in name or 'select' in name: part='scan'
        elif '_hc_' in name: part='mix'
        else:part='in_store'
    elif stage in ('out','site_attn'): part=stage
    else:continue
    sums[part,int(card)]+=float(us);per[int(layer),part,int(card)]+=float(us)
 print('MEASURED us per step in 10 full-attention layers on 0,1,2. Trace',i)
 for label in ('mix','in_store','scan','share','scores','values','out','site_attn'):
    print(label,*(round(sums[label,c],1) for c in range(3)))
 excess=sum(per[l,'site_attn',1]-max(per[l,'site_attn',0],per[l,'site_attn',2]) for l in range(3,40,4))
 print('DERIVED rank 1 excess site time',round(excess,1),'us/step,',round(excess/10,2),'us/layer')
