# Build all last-publisher tile geometries against the same production projection.
exec(open('work/early.py').read())
ks=[];runs=[];start=p.index(' k.y=up(y)');end=p.index('\n}',start)
for w in (8,9,10,11,12):
 n=(128+w-1)//w
 k=h.replace('early9',f'pub{w}').replace('W=9;',f'W={w};').replace('bounds__(576)',f'bounds__({64*w})').replace('blockIdx.x/15',f'blockIdx.x/{n}').replace('blockIdx.x%15',f'blockIdx.x%{n}').replace('REL)==14',f'REL)=={n-1}')
 if ks:k=k.replace('#include "ops/kernels/q4/vj_q4_xchg.hip"','')
 ks.append(k)
 run=p[start:end].replace('early9',f'pub{w}').replace('120,576',f'{n*8},{w*64}').replace(' k.y=up(y);',' for(auto& val:y)val=0.f; k.y=up(y);')
 runs.append('{\n'+run+'\n}')
(O/'allpub.cpp').write_text(p[:start].replace(h,'\n'.join(ks))+'\n'.join(runs)+'\n}\n')
