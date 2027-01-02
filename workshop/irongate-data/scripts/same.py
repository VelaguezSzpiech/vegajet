# old and new library play the same stored traces: times must be bit-equal
import sys,os,glob,subprocess,json
if len(sys.argv)>2:
    sys.path.insert(0,sys.argv[1]); import card
    print(json.dumps([[r[k] for k in ('us','alu','lds','dram_b','ta','instr','stall_mem','stall_lds','start_us')] for f in sys.argv[2:] for r in card.Stored(f).play([{}])])); sys.exit()
T='/srv/dev-bulk/irongate/traces/'
F=sorted(glob.glob(T+'lane12/*')+glob.glob(T+'p2/*')+glob.glob(T+'mixm6/*')[:4]+glob.glob(T+'ops3/*')[:6]+glob.glob(T+'kexp/*')[::16])
a,b=[json.loads(subprocess.run([sys.executable,__file__,d]+F,capture_output=True,text=True).stdout) for d in ('/srv/dev/projects/irongate/sim','/srv/dev/projects/irongate/simdev')]
print(len(F),'traces, equal:',a==b)
