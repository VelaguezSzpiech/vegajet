"""meas.py   MEASURED us a launch in trace64b (stamp cost off) for the launches of run.py, by shape"""
import io,contextlib,collections,statistics as st
with contextlib.redirect_stdout(io.StringIO()): exec(open('/srv/dev/projects/hy41-flash/ffn/work/gaps/parts.py').read())
def table():
    R=collections.defaultdict(list)
    for p in range(0,384,64):
        base=(sheet.B[0,p][1]+sheet.B[2,p][1])/2; full=sheet.B[1,p][1]; cost=(full-base)/max(len(sheet.L[p,c]) for c in range(3))
        for c in range(3):
            for x in sheet.L[p,c]:
                if x[6] in Z:
                    k,w,l,ex,ka=sheet.D[p,c,x[1]]; h=bytes.fromhex(ka)
                    if 'diag' in k: q=struct.unpack_from('<6I',h,184); s=(q[0],struct.unpack_from('<I',h,136)[0],q[2])
                    else: q=struct.unpack_from('<6I',h,40); s=(q[0],q[4],q[2])
                    R[w,s].append(x[4]-x[3]-cost)
    return R
if __name__=='__main__':
    for (w,s),v in sorted(table().items()): print('%-18s cols %5d piece %4d groups %3d | n %4d median %.1f (%.1f to %.1f) us a launch, %.1f us a token'%(w,*s,len(v),st.median(v),min(v),max(v),sum(v)/1152))
