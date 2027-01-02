from pathlib import Path
import hashlib, re, subprocess
out=[]
for p in sorted(Path('.').glob('vj_*.hsaco')):
    n=p.stem
    isa=Path(n+'.s').read_text();assert 's_bfe_i64' not in isa
    notes=Path(n+'.notes').read_text()
    base=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','-n','../repo/build-gpu/hsaco/'+p.name],text=True)
    def abi(s):return [l.strip() for l in s.splitlines() if re.search(r'\.(offset|size|value_kind|name|symbol|kernarg_segment_size|kernarg_segment_align|max_flat_workgroup_size|wavefront_size):',l)]
    assert abi(notes)==abi(base)
    kernels=notes.count('hidden_block_count_x'); assert kernels==(1 if 'mla' in n else 4)
    assert len(re.findall(r'\.offset:\s+24\s+\.size:\s+4\s+\.value_kind:\s+hidden_block_count_x',notes))==kernels
    for field,lim in [('private_segment_fixed_size',0),('vgpr_count',64),('sgpr_spill_count',0),('vgpr_spill_count',0),('group_segment_fixed_size',32768),('wavefront_size',64)]:
        a=list(map(int,re.findall(r'\.'+field+r':\s+(\d+)',notes)));assert len(a)==kernels and max(a)<=lim
        if field=='wavefront_size': assert min(a)==64
    size=subprocess.check_output(['size','-A',str(p)],text=True);text=int(re.search(r'\.text\s+(\d+)',size)[1]);assert text<24576
    print(n,kernels,'ABI matched; wave64 hidden_x=24, scratch/spills/BFE64=0; text',text)
    if 'gemm' in n:
        lines=isa.splitlines();bar=[i for i,l in enumerate(lines) if 's_barrier' in l]; assert len(bar)==8
        for k in range(4):
            a,b=bar[2*k:2*k+2];load=[i for i in range(a,b) if 'buffer_load' in lines[i]];assert len(load)==4
            wait=next(i for i in range(load[-1]+1,b) if 'vmcnt' in lines[i]);gap=lines[load[-1]+1:wait];dots=sum('v_dot4' in l for l in gap);assert dots==128
            print(' entry',k,'last VM load to wait:',len(gap),'intervening ISA lines,',dots,'dot4')
    else:
        inner=[l.strip() for l in isa.splitlines() if (m:=re.search(r'// ([0-9A-F]+):',l)) and 0x223c<=int(m[1],16)<=0x2408]
        print(' shared consumer 223c..2408 (including mask paths):',sum(l.startswith('v_') for l in inner),'VALU,',sum('ds_read2st64' in l for l in inner),'paired LDS reads')
    out.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.stat().st_size}  {p.name}\n')
assert len(out)==2
Path('SHA256SUMS').write_text(''.join(out))
