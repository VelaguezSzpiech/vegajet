from pathlib import Path
import subprocess as sp,re
# Reuse W59 CPU reference and ELF reader (read-only), independently check both launch schedules.
prev=Path('../w59_astra_dual/check.py').read_text()
exec(prev[:prev.index('# Run projection')].replace("['tile_pair','tile_k']","['vj_ds41_sol_dual','vj_ds41_sol_dual_256']"))
for n,k in enumerate(files):
    m=meta(k+'.hsaco'); isa=Path(k+'.isa').read_text()
    assert (m['offset'],m['size'],m['kernarg_segment_size'])==('0','160','160')
    assert int(m['vgpr_count'])<=40 and int(m['group_segment_fixed_size'])<=65536//3
    assert all(f'BROADCAST,4,{i}' in isa and f'p{i:02b}pp' in isa for i in range(4))
    s=Path(k+'.hip').read_text()
    assert ('rms_quant_row_fast<256>' if n else 'rms_quant_row_fast<vjsol::kDualThreads>') in s
    src=prev.split("src='''")[1].split("'''")[0]
    if n: src=src.replace('grid_a=40','grid_a=80').replace('group<56','group<112').replace('t<512','t<256').replace('group>=40','group>=80').replace('group%40)*32+pass_count++*16','group%80)*16+pass_count++*8')
    body=s[s.index('\n',s.index('const auto w = tb_make_srd')):s.index('    // Nonblocking')]
    body=re.sub(r'        auto words = .*?bit_cast\(uint4, words\);','',body,flags=re.S).replace('if (!lane)','if (true)')
    src+=body+'assert(pass_count==2);}} assert(checks==229376); printf("%d exact W4 lanes + packed stage and corruption control PASS\\n",checks);}\n'
    Path(k+'.cpp').write_text(src)
for k in files+['oracle']:
    sp.run(['g++','-std=c++17','-O2','-ffp-contract=off','-I../repo','-I../repo/ops/kernels','-I../repo/include',k+'.cpp','-o',k],check=True)
    sp.run(['./'+k],check=True)
