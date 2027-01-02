import re,sys,functools
sys.setrecursionlimit(20000)
for file in ['ar_mix','multi','overlap']:
 ins={}
 for l in open(file+'.dis'):
  m=re.search(r'(.*?)// ([A-Fa-f0-9]+):',l)
  if m:ins[int(m[2],16)]=m[1].strip()
 seq=list(ins);nxt=dict(zip(seq,seq[1:]))
 def edges(i):
  x=ins[i];
  if x.startswith('s_endpgm'):return []
  if 'branch' not in x:return [nxt[i]]
  k=int(x.split()[1]);j=i+4+4*(k if k<32768 else k-65536);return [j] if x.startswith('s_branch') else [nxt[i],j]
 def cfg(i):
  todo=[i];seen=set();back=[];br=[];end=[]
  while todo:
   a=todo.pop()
   if a in seen:continue
   seen.add(a)
   if ins[a].startswith('s_barrier'):br.append(hex(a))
   if ins[a].startswith('s_endpgm'):end.append(hex(a))
   for b in edges(a):
    if b<=a:back.append((hex(a),hex(b)))
    todo.append(b)
  return br,end,back
 print(file)
 for j,i in enumerate(seq):
  if ins[i].startswith('global_load_dwordx2') and 'glc slc' in ins[i] and ins[seq[j+1]].startswith('global_load_dwordx2') and 'glc slc' in ins[seq[j+1]]:
   for k in seq[j:j+75]:
    if ins[k].startswith('global_store_dword '):
     print('cell',hex(i),hex(k),ins[k],cfg(k));break
  if ins[i].startswith('s_barrier'):
   for k in seq[j-7:j]:
    if ins[k].startswith('global_store_dword '):print('flag',hex(k),hex(i),cfg(i))
 print('deadlines',sum('0x2faf081' in x for x in ins.values()),'reloads',sum('s_memrealtime' in x and 's_sub_u32' in str([ins[x] for x in seq[j+1:j+6]]) for j,x in enumerate(ins.values())))
