# Link model of one prefill exchange. Packets = one wave (64 cells of 16 B = 1024 B). Every card has one egress and one ingress server.
# Egress is a FIFO with head-of-line blocking: a packet leaves only when the target's buffer has room. No arithmetic, no DRAM time.
import heapq,random,sys
def play(N,form,x8,x16,cell,buf=32,seed=0,joint=True,gate=False,launch=2.5,poll=1.0):
    """returns end per card in us. cell: floats per 16 B on average (3 = today's cells, 3.75 = lines of 15 values). rates in B/us"""
    rng=random.Random(seed); R=[x16,x8,x16]; W=1024.; fl=64*cell
    out=[[],[],[]]; ev=[]; n=0; t_eg=[0.]*3; busy=[False]*3; q_in=[0]*3; wait=[[] for _ in range(3)]; t_in=[0.]*3; got={}; end=[0.]*3; need=[0]*3; start=[launch]*3
    def push(t,k,*a):
        nonlocal n; n+=1; heapq.heappush(ev,(t,n,k,a))
    vec=N*3072; order=lambda k: sorted(range(k),key=lambda i:i+rng.uniform(0,64))
    done_tx=[0]*3
    if form=='direct':
        k=int(-(-vec//fl))
        for c in range(3):
            for i in order(k):
                for p in range(3):
                    if p!=c: out[c].append((p,'x',i))
            need[c]=2*k; done_tx[c]=2*k
    else:
        k=int(-(-(vec/2)//fl))                     # waves of one half
        for c in range(3):
            for i in order(k):
                for p in (0,2):
                    if p!=c and not (gate and c!=1): out[c].append((p,'p',i))   # gate: cards 0 and 2 send part i when card 1's part i has come
            done_tx[c]=len(out[c]); need[c]=2*k if c==1 else k
    n_first=done_tx[:]; ready=[[],[],[]]; opened=[joint or c==1 for c in range(3)]
    def kick(c,t):
        if busy[c] or not out[c]: return
        p=out[c][0][0]
        if q_in[p]>=buf: 
            if c not in wait[p]: wait[p].append(c)
            return
        q_in[p]+=1; busy[c]=True; push(max(t,start[c])+W/R[c],'left',c,out[c].pop(0))
    for c in range(3): kick(c,start[c])
    while ev:
        t,_,k_,a=heapq.heappop(ev)
        if k_=='left':
            c,(p,kind,i)=a; busy[c]=False; t_in[p]=max(t,t_in[p])+W/R[p]; push(t_in[p],'in',c,p,kind,i)
            if kind!='s':
                n_first[c]-=1
                if n_first[c]==0 and not opened[c]:
                    opened[c]=True
                    for j in ready[c]: 
                        for q in range(3):
                            if q!=c: out[c].append((q,'s',j))
                    start[c]=t+launch
            end[c]=max(end[c],t); kick(c,t)
        elif k_=='in':
            c,p,kind,i=a; q_in[p]-=1
            for w in wait[p][:]: wait[p].remove(w); kick(w,t)
            if kind=='p':
                got[p,i]=got.get((p,i),0)+1
                if gate and c==1: out[p].append((2-p,'p',i)); kick(p,t)
                if got[p,i]==2: push(t+poll,'sum',p,i)
            else:
                need[p]-=1
                if need[p]==0: end[p]=max(end[p],t+poll)
        else:
            c,i=a
            if opened[c]:
                for q in range(3):
                    if q!=c: out[c].append((q,'s',i))
                kick(c,t)
            else: ready[c].append(i)
    assert not any(need) and not any(out)
    return [e+launch for e in end]                 # the receive launch
if __name__=='__main__':
    print('one exchange, us, slowest card | us a token (x 84 / N)')
    for name,r8,r16 in (('fitted 5.7 / 11.4',5700.,11400.),('peer write 6.85 / 12.98',6850.,12980.)):
        for N in (32,128):
            for lab,kw in (('today, 16-byte cells',dict(form='direct',cell=3)),('direct, lines',dict(form='direct',cell=3.75)),('relay, cells',dict(form='relay',cell=3)),('relay, lines, 3 launches',dict(form='relay',cell=3.75,joint=False)),('relay, lines, joint',dict(form='relay',cell=3.75)),('relay, lines, joint, gated',dict(form='relay',cell=3.75,gate=True)),('  the same, buffer 8',dict(form='relay',cell=3.75,gate=True,buf=8)),('  the same, buffer 128',dict(form='relay',cell=3.75,gate=True,buf=128))):
                e=[max(play(N,x8=r8,x16=r16,seed=s,**kw)) for s in range(3)]; m=sorted(e)[1]; print(f'{name:24} N={N:3} {lab:26}{m:8.1f} | {m*84/N:6.1f}')
