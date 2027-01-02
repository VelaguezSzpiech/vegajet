"""DERIVED instruction/traffic ceilings of this compiled structure, not simulation."""
import collections,contextlib,csv,hashlib,io,json,pathlib,re,statistics,sys
P=pathlib.Path('/srv/dev/projects/ds41-iq1m'); W=pathlib.Path(__file__).parent
E={int(r['layer']):r for r in csv.DictReader(open(P/'mri/mri_experts.csv'))}
B={'Q1_0':36,'IQ1_S':50,'IQ1_M':56,'IQ2_XS':74,'IQ2_XXS':66}
assert hashlib.sha256((W/'native_trits_v48.hsaco').read_bytes()).hexdigest() == '37f4e71c869321bfd52677beff16d85ca56735c06e8df30a89a0aec95126839d', 'Re-audit instruction interval for changed object'
isa=(W/'native_trits_v48.isa').read_text(); body=[]
# Straight-line gate and up arithmetic: first field decode through last scale multiply.
for l in isa.splitlines():
 m=re.search(r'// ([0-9A-Fa-f]+):',l)
 if m and 0x2cdc<=int(m[1],16)<0x3244:body.append(l)
assert body and not any('s_cbranch' in l or 's_branch ' in l for l in body)
ops=collections.Counter(l.strip().split()[0] for l in body)
fmas=sum(v for k,v in ops.items() if k.startswith(('v_fma_f32','v_fmac_f32')))
converts=sum(v for k,v in ops.items() if k.startswith('v_cvt_f32_f16'))
assert fmas>=64 and converts>=64,(fmas,converts)
# Count only those 128 operations; all decode, reductions and other arithmetic free.
minimum_pair_valu=fmas+converts
floor=6*768*5*minimum_pair_valu/(60*1725)
all_valu=sum(v for k,v in ops.items() if k.startswith('v_'))
fullfloor=6*768*5*all_valu/(60*1725)
out={'label':'DERIVED candidate-specific ceiling','object_sha256':hashlib.sha256((W/'native_trits_v48.hsaco').read_bytes()).hexdigest(),
'body_start_inclusive':'0x2cdc','body_end_exclusive':'0x3244','body_ops':dict(ops),'minimum_pair_valu':minimum_pair_valu,'straight_line_pair_valu':all_valu,'minimal_ALU_floor_us':floor,'straight_line_ALU_floor_us':fullfloor,
'assumptions':['Ideal 1 Wave64 VALU instruction per CU-cycle, 60 CUs at 1725 MHz. 5 waves per output row; gate/up pair counted together.',
'128+ mandatory FP32 products/conversions counted from compiled straight-line body, decode/reduction work free in minimal case.',
'Full straight-line VALU count charges every v_ instruction only one CU-cycle; memory instructions and all non-VALU work free.',
'Other expert kernels get native bytes/842 GB/s plus 1.6us with FREE arithmetic; no concrete implementation for them.',
'Candidate floor=max(memory, ALU)+1.6us; slower cases optimistically retain old kernel. Same replay dependencies and routes.',
'Replay discrepancy 273.185/20.817us at 1200/1M; coordinator envelope 20-400us. Conditional, not universal.']}
for ctx in (1200,1047920):
 sys.argv=['dag',str(P/f'clctx/work/traces/comb2.p{ctx}.tsv'),'1','1'];ns={'__name__':'replay'}
 with contextlib.redirect_stdout(io.StringIO()):exec(compile((P/'clattn/work/dagbase.py').read_text(),'dagbase.py','exec'),ns)
 vals=collections.defaultdict(list)
 for sample in ns['res']:
  N,dep,pure,role,Q,T,first,tail,by=ns['build'](sample)
  def replay(p):return ns['span'](N,dep,p,Q,first,lambda q,i:True)[0]+tail
  base=replay(pure)
  for case in ('all_native','all_iq_native','all_iq_minimal_alu','all_native_full_alu'):
   p=dict(pure);counts=collections.Counter()
   for k in N:
    if k.part!='routed':continue
    op='gate_up' if k.n.startswith('gu_') else 'down' if k.n.startswith('down_') else None
    if not op:continue
    fmt=E[k.layer][op+'_format']
    if case.startswith('all_iq') and fmt=='Q1_0':continue
    mem=6*768*5120//256*(2 if op=='gate_up' else 1)*B[fmt]/842000
    alu=0.
    if fmt=='IQ1_S' and op=='gate_up':
     if case=='all_iq_minimal_alu':alu=floor
     if case=='all_native_full_alu':alu=fullfloor
    p[k]=min(p[k],max(mem,alu)+1.6);counts[k.r]+=1
   expected=52 if case.startswith('all_iq') else 80
   assert all(counts[r]==expected for r in range(3)),counts
   vals[case+'_ceiling_us'].append(base-replay(p))
 out[str(ctx)]={k:{'mean':round(statistics.mean(v),3),'min':round(min(v),3),'max':round(max(v),3)} for k,v in vals.items()}
print(json.dumps(out,indent=2))
