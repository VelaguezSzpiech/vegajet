"""Partial read of completed cohorts. No write to the run."""
import json,re,statistics as s
t=None;data={}
for l in open("live.log"):
 if l.startswith("S4_ARM "):
  _,i,trial,arm,op,label,prefix,c,k,n,scale=l.split()
  t=(arm,prefix,c,label,k,scale);r=[];wall={};times={}
 if l.startswith('WALL '):wall[int(l.split()[1])]=float(l.split()[2])
 if l.startswith('ANSWER '):times[int(l.split()[1])]=float(l.split()[3])
 if l.startswith('VJ_M5N_RESULT '):r.append(json.loads(l.split(' ',1)[1]))
 if l.startswith('S4_DONE ') and r:
  data[t]=r
  if op=='direct' and k=='2':
   rate=[(len(q['ids'])-1)*1000/wall[q['id']] for q in r]
   print(arm,prefix,c,label,round(s.median(rate),1),round(min(rate),1),min(len(q['ids'])for q in r))
  if op=='answer' and k=='2':
   print(arm,prefix,c,label,scale,round(s.mean(times.values())),sum(q['ended']=='eos' for q in r))
