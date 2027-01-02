import csv,itertools
D='/srv/dev/projects/qwen4-race/swarm/mri/'
for m in ['16','30']:
 t={(int(r['layer']),r['part']):[float(r[f'card{i}_us']) for i in range(3)] for r in csv.DictReader(open(D+'trace_layers.csv')) if r['context']=='118K' and r['drafts']=='0' and r['chats']==m}
 def layer(l,part):return t[l,part]
 def path(l,b):
  # two barriers/layer. after attention exchange the devices resume together.
  mix,route,up,dn=[layer(l,p) for p in ['mix in, experts','router','experts up','experts down']]
  u5=(up[0]+up[2])/2; d5=(dn[0]+dn[2])/2
  # observed difference per block. Down keeps 8 lanes, even when width falls.
  slope=up[1]-u5+dn[1]-d5
  return max(mix[i]+route[i]+up[i]+dn[i]+slope*(b[i]-[5,6,5][i]) for i in range(3))
 base=(5,6,5)
 def total(b):return sum(path(l,b) for l in range(40))
 choices=list((i,j,16-i-j) for i in range(1,9) for j in range(1,9) if 1<=16-i-j<=8)
 print(m,'fixed delta us',sorted((round(total(b)-total(base),1),b) for b in choices)[:4]);print('adaptive delta',sum(min(path(l,b) for b in choices) for l in range(40))-total(base))
 print('fractional optimistic delta',sum(min(path(l,b) for b in [(i/100,j/100,16-(i+j)/100) for i in range(490,570,2) for j in range(490,570,2)]) for l in range(40))-total(base))
 for p in ['exchange, attention','exchange, experts']:
  print(p,[(round(sum(layer(l,p)[i] for l in range(40) if ('full in' in [name for x,name in t if x==l])==full),1)) for full in [True,False] for i in range(3)])
 print('cards us',sum(float(r['critical_path_us']) for r in csv.DictReader(open(D+'trace_parts.csv')) if r['context']=='118K' and r['drafts']=='0' and r['chats']==m))
