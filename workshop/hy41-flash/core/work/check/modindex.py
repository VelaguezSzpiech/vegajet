# modindex.py READELF MODDIR > index: "module kernel explicit_argument_bytes kernarg_segment_bytes" for every kernel of every module
import subprocess,sys,re,glob,os
for f in sorted(glob.glob(sys.argv[2]+'/*.hsaco')):
    t=subprocess.run([sys.argv[1],'--notes',f],capture_output=True,text=True,timeout=30,check=True).stdout
    body=t.split('amdhsa.kernels:')[1].split('amdhsa.target:')[0]
    for k in re.split(r'\n  - ',body)[1:]:
        n=re.search(r"\.symbol:\s+'?(\w+)\.kd",k).group(1); seg=int(re.search(r'\.kernarg_segment_size:\s+(\d+)',k).group(1))
        a=[int(o)+int(s) for o,s,v in re.findall(r'\.offset:\s+(\d+)\s+\.size:\s+(\d+)\s+\.value_kind:\s+(\w+)',k) if not v.startswith('hidden')]
        print(os.path.basename(f),n,max(a or [0]),seg)
