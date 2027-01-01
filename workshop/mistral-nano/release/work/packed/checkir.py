"""irgate.py BUILD: the Iron Rule's compiler rules on every GPU function of a build, without claiming a speed proof.
The proposals leave the verdict out on purpose: 'verdict' is then reported as open, all other rules are really checked."""
import json,subprocess,sys,re,glob,os,collections
M=os.path.abspath('packed/ir'); b=sys.argv[1]; os.makedirs('irgate',exist_ok=True)
DYN=json.load(open('irdyn.json')) if os.path.exists('irdyn.json') else {}
DYN["vj_m5n_attn_chunk"]=24576 # k.attn_chunk.group += kLaneChunkLds
lim={}
for l in open('../src/ops/kernels/hsaco_gates.txt'):
    p=l.split('#')[0].split()
    if len(p)>1 and p[1] in('stream','tiled'): lim[p[0]]=int(p[2]) if len(p)>2 and p[2].isdigit() else {'stream':48,'tiled':64}[p[1]]
n=ok=0; bad=collections.Counter()
for f in sorted(glob.glob(b+'/*.co')):
    s=subprocess.run(['/opt/rocm-6.4.1/llvm/bin/llvm-readelf','-sW',f],capture_output=True,text=True).stdout
    for k in sorted(set(re.findall(r'(\w+)\.kd\b',s))):
        n+=1; p=f'packed/irgate/{k}.json'; json.dump({'kernels':[{'name':k,'max_vgpr':lim.get(k,48),'max_flat_load':0,'max_spills':0,**({'dynamic_lds_bytes':DYN[k]} if k in DYN else {})}]},open(p,'w'))
        r=subprocess.run([sys.executable,'-B',M+'/tools/iron_rule_compiler_gate.py','--hw',M+'/specs/hw/3x_mi50_gfx906.json','--proposal',p,'--hsaco',f],capture_output=True,text=True,cwd=os.getcwd())
        try: d=json.loads(r.stdout)
        except Exception: print(f,k,'NO RESULT',(r.stdout+r.stderr)[-300:]); bad['no result']+=1; continue
        dr=[x for x in d.get('drift_items',[]) if x.get('metric')!='verdict']
        if 'error' in d or dr: print(os.path.basename(f),k,d.get('error',''),[{q:x.get(q) for q in('metric','op','expected','actual','error') if q in x} for x in dr]); bad.update(x.get('metric') for x in dr or [{'metric':'error'}])
        else: ok+=1
print(f'{ok} of {n} functions keep every compiler rule; findings: {dict(bad)}; speed proof: none (no Nano baseline in the prover)')
