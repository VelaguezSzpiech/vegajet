from ideas6 import *
VG={}
for li in open('vgpr.txt'):
    q=li.split()
    if len(q)==2: VG[q[0].strip("'")]=int(q[1])
W9=('iq3s','iq3xxs','iq2s','iq2xxs'); name=lambda r:f'vj_hy41_pre_{r[2]}_{r[3]}_v{9 if r[3] in W9 else 7}_t{r[4]}'
cap=np.array([256//((VG[name(r)]+3)//4*4) for r in R]); need=np.where(up,4,6)
c0=mod(x,byv,True); A=B*(v+m+l*ld)*CY*a; t=(y-c0[0]-c0[2])/A      # tail in waves, launch by launch
rnd=np.ceil(G/st)
for d in (True,False):
    for c in sorted(set(cap[up==d])):
        z=(up==d)&(cap==c); print('up' if d else 'down','waves that fit',c,'needed',4 if d else 6,'n',z.sum(),'tail in waves: 1 round %.2f, 2 rounds %.2f'%tuple(np.median(t[z&(rnd==k)]) if (z&(rnd==k)).any() else np.nan for k in (1,2)), 'by rest of the last round',' '.join('%d/4:%.2f'%(q+1,np.median(t[z&((((G-1)%st)*4//st)==q)])) for q in range(4) if (z&((((G-1)%st)*4//st)==q)).any()))
print('time a wave share by number of groups, medians: is a full round of 240 (360) dearer than 180?')
for d,fm_,tt in ((True,'iq4xs',4),(True,'iq2s',4),(True,'iq3s',4),(True,'iq4xs',1),(True,'iq3s',2),(False,'iq4xs',4),(False,'iq4xs',2)):
    z=[(r[6],r[7]) for r in R if (r[2]=='up')==d and r[3]==fm_ and r[4]==tt]; bins={}
    for g_,u_ in z: bins.setdefault(g_//20*20,[]).append(u_)
    print(' ','up' if d else 'down',fm_,'T%d'%tt,' '.join('%d:%.0f'%(k,np.median(q)) for k,q in sorted(bins.items())))
