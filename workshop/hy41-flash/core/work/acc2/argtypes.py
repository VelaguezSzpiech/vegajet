import subprocess,sys,re,glob
want={'vj_hy41_attend':40,'vj_hy41_dense':48,'vj_hy41_expert_down':40,'vj_hy41_expert_up':48,'vj_hy41_hc_site':56,'vj_hy41_q8s_in4':16}
for f in sorted(glob.glob('/srv/dev-bulk/builds/hy41/core/mod/*.hsaco')):
    t=subprocess.run([sys.argv[1],'--notes',f],capture_output=True,text=True,timeout=20).stdout
    for k in re.split(r'\n  - (?=\.)',t):
        n=re.search(r'^\s*\.name:\s+(vj_\w+)\s*$',k,re.M)
        n=[x for x in re.findall(r'\.symbol:\s+\'?(\w+)\.kd',k)]
        if not n or n[0] not in want: continue
        a=[(int(o),int(s),v) for o,s,v in re.findall(r'\.offset:\s+(\d+)\s+\.size:\s+(\d+)\s+\.value_kind:\s+(\w+)',k)]
        o=want[n[0]]; print('ARGTYPE',f.split('/')[-1],n[0],'+%d'%o,[x for x in a if o-4<x[0]+x[1]-1 and x[0]<o+8])
