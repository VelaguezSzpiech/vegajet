#!/usr/bin/env python3
# Compare FLOWTOP/prefill-flow phase logs against the IQ1_M quality log and IQ1_S plain log.
import re,sys,math
def read_flow(path):
    top={}; loss={}; rows={}
    pat_top=re.compile(r'^FLOWTOP phase=(\S+) pos=(\d+) greedy=(\d+)$')
    pat_loss=re.compile(r'^MEASURED prefill-flow phase=(\S+) next-token loss ([-\d.eE]+) nats over (\d+)')
    pat_row=re.compile(r'^MEASURED prefill-flow phase=(\S+) rows=(\d+) ')
    for line in open(path,errors='ignore'):
        line=line.rstrip('\n')
        m=pat_top.match(line)
        if m: top[(m[1],int(m[2]))]=int(m[3]); continue
        m=pat_loss.match(line)
        if m: loss[m[1]]=(float(m[2]),int(m[3])); continue
        m=pat_row.match(line)
        if m: rows[m[1]]=int(m[2])
    return top,loss,rows
def read_m(path):
    nll={}; greedy={}
    pat_q=re.compile(r'^MEASURED quality phase=(\S+) pos=(\d+) nll=([-\d.eE]+) margin=([-\d.eE]+)')
    pat_g=re.compile(r'^MEASURED T1 phase=(\S+) pos=(\d+) .*greedy=(\d+)')
    for line in open(path,errors='ignore'):
        line=line.rstrip('\n')
        m=pat_q.match(line)
        if m: nll[(m[1],int(m[2]))]=float(m[3])
        m=pat_g.match(line)
        if m: greedy[(m[1],int(m[2]))]=int(m[3])
    return nll,greedy
def main():
    flow=sys.argv[1]; mlog=sys.argv[2] if len(sys.argv)>2 else '/srv/dev/projects/ds41-iq1m/iq1s/work/M_qnew.log'
    top,loss,rows=read_flow(flow); mnll,mg=read_m(mlog)
    total=agree=0; loss_sum=0.0; loss_n=0; d_sum=0.0; d_n=0
    for ph in sorted(loss):
        nll,n=loss[ph]; loss_sum+=nll*n; loss_n+=n; rowsn=rows.get(ph,0)
        K=[k for k in top if k[0]==ph and k in mg]
        ag=sum(top[k]==mg[k] for k in K)
        agree+=ag; total+=len(K)
        M=[mnll[k] for k in mnll if k[0]==ph]
        mmean=sum(M)/len(M) if M else float('nan')
        d_sum+=nll*n - sum(M); d_n+=n
        print(f'{ph}: rows={rowsn} flow_loss={nll:.6f} M_loss={mmean:.6f} delta={nll-mmean:+.6f} top1 vs M={ag}/{len(K)}={100*ag/max(1,len(K)):.2f}%')
    if total:
        print(f'TOTAL top1 vs M={agree}/{total}={100*agree/total:.3f}% flow_loss={loss_sum/loss_n:.6f} M_loss={(loss_sum-d_sum)/loss_n:.6f} delta={d_sum/loss_n:+.6f}')
if __name__=='__main__': main()
