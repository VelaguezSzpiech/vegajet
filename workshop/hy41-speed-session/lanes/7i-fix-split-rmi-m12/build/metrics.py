from pathlib import Path
import hashlib, re, csv, sys
root = Path(__file__).resolve().parent
rows = [('base','rmi_in4_k4'), ('old','rmi_in4_m12'), ('new','rmi_in4_m12'), ('base','split_first2_rows'), ('base','split_first2_walk4'), ('old','split_first2_walk4_m12'), ('new','split_first2_walk4_m12'), ('base','split_pick2_rows'), ('old','split_pick2_m12'), ('new','split_pick2_m12'), ('old','rmi_val_m12'), ('new','rmi_val_m12')]
report=csv.writer(sys.stdout,lineterminator='\n')
report.writerow('variant symbol text_B VGPR SGPR LDS_B scratch_B VGspill SGspill KA_B maxWG insns waits vm0 lgkm0 barrier x4 s_load_x4 s_load_x8 s_load_x16 glc_slc_load glc_slc_store atomic'.split())
for which,suffix in rows:
    name = 'vj_hy41_'+suffix
    file = (root if which=='new' else root/'before') / ('vj_hy41_rmi' if suffix=='rmi_in4_k4' else name)
    elf = file.with_suffix('.meta').read_text()
    meta = next(m for m in elf.split('  - .args:') if re.search(r'\.name:\s+'+name+r'\s',m))
    start,n = re.search(r'([\da-f]+)\s+(\d+) FUNC .*? '+name+r'\n',elf).groups()
    start=int(start,16); n=int(n)
    fields=[int(re.search(r'\.'+f+r':\s+(\d+)',meta).group(1)) for f in ('vgpr_count','sgpr_count','group_segment_fixed_size','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','kernarg_segment_size','max_flat_workgroup_size')]
    insns=[]
    for line in file.with_suffix('.isa').read_text().splitlines():
        m=re.search(r'//\s*([0-9a-fA-F]+):',line)
        if m and start<=int(m.group(1),16)<start+n: insns.append(line.split('//')[0].strip())
    if which=='new':
        assert fields[0] <= {'rmi_in4_m12':40, 'rmi_val_m12':23, 'split_first2_walk4_m12':64, 'split_pick2_m12':25}[suffix]
        assert not any(fields[3:6]) and fields[2]<=12288 and n<24576
        assert int(re.search(r'\.text\s+PROGBITS\s+\w+\s+\w+\s+(\w+)',elf).group(1),16)==n
    report.writerow([which,suffix,n,*fields,len(insns),*(sum(bool(re.search(p,s)) for s in insns) for p in (r'^s_waitcnt ',r'vmcnt\(0\)',r'lgkmcnt\(0\)',r'^s_barrier',r'^global_load_dwordx4 ',r'^s_load_dwordx4 ',r'^s_load_dwordx8 ',r'^s_load_dwordx16 ',r'^global_load.*glc slc',r'^global_store.*glc slc',r'^global_atomic'))])
objects=sorted(root.glob('vj_hy41_*.hsaco')); assert len(objects)==4
(root/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()} {f.stat().st_size} {f.name}\n' for f in objects))
for line in (root/'SHA256SUMS').read_text().splitlines():
    sha,n,name=line.split(); f=root/name
    assert int(n)==f.stat().st_size and sha==hashlib.sha256(f.read_bytes()).hexdigest()
