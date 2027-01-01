"""Reconcile successful sparse7 full-length steps and preceding MTP append work."""
import json,re,statistics as st,collections
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parent.parent
a={};live=None;arms=[];last=None
for line in open(W/'sparse7.log'):
 if line.startswith('ARMGO '):
  live=None
  ctx,mode,k,sc=map(int,line.split()[1:])
  if ctx==250007 and mode in [1,3]:
   live=(mode,k,sc);rec=[];prev=None;lanes=[];qual=True
 elif live and line.startswith('LANE '):
  t,l,out,kept,dep=map(int,line.split()[1:])
  assert out<=256 and kept>=1 and dep>=kept-1
  lanes.append((t,l,out,kept,dep))
 elif live and line.startswith('STEP '):
  _,t,act,m,nt,v,d,stamp=line.split()
  t,act,m,nt=map(int,[t,act,m,nt]);v,d,stamp=map(float,[v,d,stamp])
  assert len(lanes)==act and len(set(i[1] for i in lanes))==act and all(i[0]==t for i in lanes)
  assert sum(i[3]for i in lanes)==nt and sum(i[4]+1 for i in lanes)==m
  gap=1000*(stamp-prev)-v-d if prev is not None else np.nan
  p=rec[-1][3]-10 if prev is not None else 0
  # The previous step's kept rows minus the ten already written by MTP.
  # At first step or whenever fewer than ten chats remain, handle separately.
  rec.append((t,act,m,nt,v,d,gap,p));lanes=[];prev=stamp
 elif live and line.startswith('VJ_M5N_LANES '):
  info=json.loads(line.split(' ',1)[1]); assert info['tokens']==2550
  assert abs(sum(z[4]+z[5] for z in rec)-info['decode_ms'])<.0006
  assert abs(sum(z[5] for z in rec)-info['draft_ms'])<.0006
  assert info['steps_ahead']==0
  print(live,'all steps',len(rec),'draft runs',info['draft_runs'],'drafts',info['drafts'],'ahead',info['steps_ahead'],'total ms',info['decode_ms'])
  a.setdefault(live,[]).extend(z for z in rec if z[1]==10);live=None
for key in sorted(a):
 b=np.array(a[key]);print('arm',key,'columns n verify mean draft mean mean/P50/P90 residual, P10/P50/P90 draft, prev append rows, current draft >1.15 ms')
 for m in (0,15,20):
  u=b[b[:,2]==m] if m else b
  t,act,M,nt,V,D,G,P=u.T
  print('M',m,len(u),*np.round([V.mean(),D.mean(),np.nanmean(G),*np.nanpercentile(G,[50,90]),*np.percentile(D,[10,50,90]),P.mean(),(D>1.15).mean()],5))
 if key[1]==1:
  print('K1 draft by previous accepted count. Includes append recording owed from commit. Empty first rounds counted as zero.')
  for i in range(11):
   d=b[b[:,7]==i,5]
   if len(d):print(i,len(d),*np.round([np.mean(d),*np.percentile(d,[10,50,90])],4))
print('first step MTP-only proxy across sparse7 K1/K2, no append')
print(np.round([z[5] for key,b in sorted(a.items())for z in b if z[0]==1],5))
print('Wall minus max device span ms. Separate unprofiled and profiled replays.')
p={}
for line in open(W/'sparse7.buckets'):
 mode,m,rank,*_,span=map(float,line.split())
 p.setdefault((int(mode),int(m)),[]).append(span)
for key,x in sorted(p.items()):
 if key[1]!=20:continue
 y=[float(line.split()[3].split('=')[1]) for line in open(W/'sparse7.txt')if line.startswith('wall %d %d '%key)]
 print(key,np.round(y,5),max(x),round(np.mean(y)-max(x),6))
for key in [(1,1,0),(1,2,5),(3,2,5)]:
 b=np.array(a[key])
 print(key,'M15/M20 active records with direct-path append (8+ rows), and other append buckets.')
 for m in (15,20):
  u=b[b[:,2]==m]
  z=u[:,7]
  print(m,'prev append none/1-7/8+',int(np.sum(z==0)),int(np.sum((z>=1)&(z<8))),int(np.sum(z>=8)),'current extra kept rows',round(np.mean(u[:,3]-10),4),'first 32 rounds mean draft',round(np.mean(u[u[:,0]<=32,5]),5))
print('rank1 packed FP16 M20 full vocabulary output times in us')
q={}
for line in open(W/'sparse7.log'):
 if line.startswith('path rank 1:'):q={}
 if line.startswith('path rank 1 '):
  g=line.split();q[g[3]]=float(g[8])
  if all(key in q for key in ('vj_m5n_packed_score/2560','vj_m5n_full_chunk/320','tile2d/5464','collapse/6840','vj_m5n_argmax_part/860','vj_m5n_argmax_final/20')):
   for key in ('tile2d/5464','collapse/6840','vj_m5n_argmax_part/860','vj_m5n_argmax_final/20'):print(key,q[key])
   break
