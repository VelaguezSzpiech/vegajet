exec(open('build_spec.py').read().split('cfg=dict')[0])
per=[sum(n//384 for t,_,_,n in rows if t.startswith('blk.%d.'%l) and '_exps' in t) for l in range(40)]
dense=[0]*3
for rank in range(3):
 for t,kind,d,n in rows:
  if '_exps' in t or 'token_embd' in t: continue
  if any(k in t for k in ('attn_q_b','attn_output_a','attn_output_b')): n=n//8*[3,2,3][rank]
  elif t=='output.weight': n=n//d[1]*(d[1]//3+int(rank<d[1]%3))
  elif '_shexp' in t or 'engram_kv' in t: n//=3
  dense[rank]=(dense[rank]+255)//256*256+n
print('DERIVED dense',dense)
for h in [254,255,256,263,270,275]:
 used=reg=0
 cold=[0]*3
 with open(f'h{h}.place','w') as f:
  for l,n in enumerate(per):
   for e in range(384):
    hot=(e+10*l)%384<h
    print(l,e,n,int(hot),file=f)
    if hot:continue
    for i,b in enumerate([4,2,3] if e%2==0 else [3,2,4]):
     x=n*b//9; cold[i]=max(cold[i],x)
     if used+x>2**30: reg+=2**30-used;used=0
     used+=x;reg+=x
 print('DERIVED',h,'hot',sum(per)*h/2**30,'reg',math.ceil(reg/4096)*4096/2**30)
 for head in ([0]*3,[2628472832,2900037632,2694205440],[1558925312,1704660992,1561743360]):
  print(' external MiB remaining incl window/scratch/AR',[(int(30.2*2**30)-head[r]-math.ceil((dense[r]+sum(per)*h//3+36*cold[r]+890*2**20)/4096)*4096)//2**20 for r in range(3)])
