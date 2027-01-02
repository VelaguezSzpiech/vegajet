# Ranking of the whole prefill at 128 rows, us a token. m = MEASURED single launches at 128 rows on card 0 (v7-128-c0, pq2 rows2), s = scaled from the whole-model run at 32 rows (v8-b32-speed).
import re
N=128; W,S=30,12
t=open('/srv/dev/projects/hy41-flash/prefill/work/cards/v7-128-c0.log').read()
def grab(head): b=t[t.index(head):]; b=b[b.index('MEASURED'):]; return [(m[1],int(m[2]),int(m[3]),float(m[4])) for m in re.finditer(r'^  (\w+)\s+(\d+) x (\d+)\s+([\d.]+) us',b.split('\nPASS')[0],re.M)]
w=grab('attention layer 2 (window)'); a=grab('attention layer 1 (sparse), positions 0'); z=grab('attention layer 1 (sparse), positions 1920'); f=grab('[v7] FFN layer 30')
mid=[(x[0],x[1],x[2],(x[3]+y[3])/2) for x,y in zip(a,z)]
def at(i): return (W*w[i][3]+S*mid[i][3])/N
F=60*64*1.725e9; B=842e9; fm=lambda macs: macs/F*1e6
P={}
site=[0,1,2,14,15,16,17]
P['sites (2 a layer)']=(sum(at(i) for i in site),'m',84*(2*12288+3072)*4/B*1e6)     # streams read and written, x written
hw,hs=22*256,11*256
P['qa+gate']=(at(3),'m',fm((W*(1024+hw)+S*(1024+hs))*3072)); P['kv_a']=(at(4),'m',fm(42*576*3072)); P['query norm']=(at(5),'m',0)
P['q_b']=(at(6),'m',fm((W*hw+S*hs)*1024)); P['k_b']=(at(7),'m',fm((W*22+S*11)*512*192)); P['turn+attn_gate']=(at(8)+at(12),'m',0)
pos=lambda d: fm((W*22*528+S*11*1024)*d); P['attend (scores)']=(at(9),'m',pos(576)); P['values']=(at(10),'m',pos(512)); P['v_b (latents)']=(at(11),'m',fm((W*22+S*11)*256*512)); P['out']=(at(13),'m',fm((W*hw+S*hs)*3072))
g=lambda i: f[i][3]*41/N
P['router']=(g(0),'m',fm(41*512*3072)); P['routed_down+shared gate/up']=(g(1),'m',fm(41*2560*3072)); P['top16+plan+gather+act+combine']=(g(2)+g(3)+g(4)+g(5)+g(10)+g(16),'m',0)
P['expert up']=(sum(g(i) for i in range(6,10)),'m',fm(41*16*2*512*1536)); P['expert down']=(sum(g(i) for i in range(11,15)),'m',fm(41*16*512*1536)); P['shared_down']=(g(15),'m',fm(41*3072*512)); P['routed_up']=(g(17),'m',fm(41*3072*1536))
P['exchanges (2 a layer)']=(424,'s',301); P['index, engram, turn, dense layer 0']=(79/4+66.3*0+18.6/2+29.7+13.3+2.4+20+3.5,'s',None); P['head']=(142/4,'s',fm(40277*3072/128))
T=sum(v[0] for v in P.values()); print('names in order',[x[0][11:] for x in w]); print(f'sum {T:.0f} us a token = {1e6/T:.0f} tok/s')
for k,v in sorted(P.items(),key=lambda x:-x[1][0]): print(f'{k:36}{v[0]:7.0f} {v[1]} floor {"-" if v[2] is None else round(v[2]):>5} above {"-" if v[2] is None else round(v[0]-v[2]):>5}')
D=['qa+gate','kv_a','q_b','k_b','v_b (latents)','out','router','routed_down+shared gate/up','shared_down','routed_up']
print('all dense products',round(sum(P[k][0] for k in D)),'floor',round(sum(P[k][2] for k in D)))
