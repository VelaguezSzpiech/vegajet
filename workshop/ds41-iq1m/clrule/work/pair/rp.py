import sys,glob; sys.path.insert(0,'/srv/dev/projects/irongate/simdev'); import card
P=[{},{"fair":1},{"sm_port":4},{"sm_port":4,"sm_miss":10,"sm_map":1},{"fair":1,"sm_port":4,"sm_miss":10,"sm_map":1}]
F=sorted(glob.glob('/srv/dev/projects/ds41-iq1m/clrule/work/pair/tr/*.trc'))
Y=[card.Stored(f).play(P) for f in F]
for f,y in zip(F,Y): print({k:round(y[0][k],2) for k in ('us','alu','lds','dram_b','l2_b','l1_b','vmem','instr','at_once','stall_mem','ta')})
for k,p in enumerate(P): print(p,[round(y[k]['us'],2) for y in Y],'fused - parts %.2f'%(Y[2][k]['us']-Y[0][k]['us']-Y[1][k]['us']))
