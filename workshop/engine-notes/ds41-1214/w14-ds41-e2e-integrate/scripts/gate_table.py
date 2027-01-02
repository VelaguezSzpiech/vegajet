import re,subprocess,sys,os
H,T,ks=sys.argv[1],sys.argv[2],sys.argv[3].split()
LL='/opt/rocm/lib/llvm/bin/llvm-readelf'
print("| object | kernel | VGPR | SGPR | spills v/s | scratch B | LDS B | gate | .text(obj) B | s_bfe_i64 | wbinvl1 | scratch insn | lds-dma |")
print("|---|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|")
allok=True
for k in ks:
    f=f"{H}/{k}.hsaco"
    if not os.path.exists(f): print(f"| {k} | COMPILE FAILED | | | | | | FAIL |"); allok=False; continue
    g=subprocess.run([T+'/vj_hsaco_gate',f],capture_output=True,text=True)
    sc=subprocess.run([T+'/vj_isa_scan',f],capture_output=True,text=True)
    ok = g.returncode==0 and sc.returncode==0
    txt=re.search(r'text=(\d+) B',sc.stdout); txt=txt.group(1) if txt else '?'
    s=open(f"{H}/{k}.s").read()
    n=lambda p: len(re.findall(p,s))
    notes=subprocess.run([LL,'--notes',f],capture_output=True,text=True).stdout
    for blk in re.split(r'\n  - \.args:',notes)[1:]:
        nm=re.search(r'\.symbol:\s+(\S+)\.kd',blk)
        def g1(key):
            m=re.search(r'\.'+key+r':\s+(\d+)',blk); return int(m.group(1)) if m else 0
        nm=nm.group(1)
        # field order in notes: agpr_count first of each kernel block in this ROCm
        print(f"| {k} | `{nm[:60]}` | {g1('vgpr_count')} | {g1('sgpr_count')} | {g1('vgpr_spill_count')}/{g1('sgpr_spill_count')} | {g1('private_segment_fixed_size')} | {g1('group_segment_fixed_size')} | {'PASS' if ok else 'FAIL'} | {txt} | {n('s_bfe_i64')} | {n('buffer_wbinvl1')} | {n('scratch_')} | {n(r'buffer_load_dword.*lds')} |")
    allok&=ok&(n('s_bfe_i64')==0)&(n('buffer_wbinvl1')==0)&(n('scratch_')==0)
print("\nOVERALL:", "PASS" if allok else "FAIL")
