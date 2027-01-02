import sys,subprocess,re
RE=subprocess.check_output(["python3","-c","import sys;sys.path.insert(0,'/srv/dev-bulk/vj-ds41-swarm/repo/tools');import vj_strict_gate as g;print(g.LLVM_READELF)"]).decode().strip()
sys.path.insert(0,'/srv/dev-bulk/vj-ds41-swarm/repo/tools')
import vj_strict_gate as g
for f in sys.argv[1:]:
    print("==",f)
    for k in g.parse_amdhsa_notes(f):
        print(f"{k['name']:34s} V={k['vgpr']:>3} S={k['sgpr']:>3} LDS={k['lds']:>6} SCR={k['scratch']:>4} TEXT={k['text']:>5} spill={k['sgpr_spill']}/{k['vgpr_spill']}")
