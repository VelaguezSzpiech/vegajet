exec(open('report.py').read().split('for case,rr in rounds.items()')[0])
for n in [8,10]:
 rr=[r for r in rounds[n,3][1:] if r['width']==2*n and r['draftrows']==n]
 a=Counter()
 for r in rr:
  for key,val in r.items():
   if ' 'not in key:continue
   p,k=key.split()
   if k=='idle':name='idle'
   elif p=='D':name='draft vocab' if 'draft_' in k else 'draft body'
   elif 'gemv' in k or k in ('wave64','merge64','norm64'):name='dense'
   elif 'fmv' in k:name='dense+idxproj'
   elif 'router' in k or 'stage1' in k:name='stage1'
   elif 'stage2'in k:name='stage2'
   elif 'down_mix' in k:name='down'
   elif 'attn' in k:name='attn'
   elif 'recur' in k:name='GDP'
   elif 'ar_mix' in k:name='AR'
   elif 'up_lat' in k:name='lat'
   elif 'block' in k or 'idx_' in k:name='index'
   else:name='etc'
   a[name]+=val/len(rr)
 print(n,[(k,round(v,5))for k,v in sorted(a.items())],sum(a.values()),'host',mean(sum(r[k]for k in 'DVC')for r in rr)-sum(a.values()))
