from pathlib import Path
import subprocess as sp, msgpack, re, os
os.environ.update(VJ_ALLOW_GPU='0',TMPDIR=str(Path.cwd()))
K=Path('../repo/ops/kernels')
def meta(name):
    note=sp.check_output(['readelf','-n',name+'.hsaco'],text=True)
    m=msgpack.unpackb(bytes.fromhex(note.split('description data:')[1]))
    assert m['amdhsa.target'].endswith('gfx906')
    k,=m['amdhsa.kernels']
    return k
base=meta('base')
helpers=(K/'vj_ds41_verify_m.hip').read_text()
codec=helpers[helpers.index('VJ_V_HD uint32_t vbfi'):helpers.index('VJ_V_HD uint32_t q3_code')]
codec+=helpers[helpers.index('VJ_V_DEV int32_t dot_q3('):helpers.index('// Half-dot forms')]
for name in ['wave','panel','stripe']:
    k=meta(name)
    for key in ['.args','.name','.symbol','.kernarg_segment_size','.kernarg_segment_align','.wavefront_size','.max_flat_workgroup_size']:
        assert k[key]==base[key], key
    assert k['.name']=='vj_verify_pmc_down12' and k['.args'][1]['.value_kind']=='hidden_block_count_x' and k['.args'][1]['.offset']==112
    assert not any(k[x] for x in ['.private_segment_fixed_size','.vgpr_spill_count','.sgpr_spill_count'])
    assert k['.group_segment_fixed_size']<=12288 and k['.vgpr_count']<=40
    isa=Path(name+'.isa').read_text()
    assert not re.search(r'v_mul_lo_u32|s_bfe_i64|\bflat_|buffer_load.*\b(?:glc|slc)\b',isa)
    assert len(re.findall(r'v_dot4_i32_i8',isa))==48
    print(name,'ABI PASS: exact .args, hidden=112, segment=368, ISA PASS',flush=True)
    src=Path(name+'.hip').read_text()
    plan=src[src.index('struct Plan'):src.index('struct W {')]
    # Replay classification and sort in barrier-separated phases. Each ballot
    # re-evaluates its HIP predicate over all 64 lanes of the wave.
    plan=plan.replace('unsigned np, unsigned t) {','unsigned np) { for(unsigned t=0;t<256;++t){').replace('__syncthreads();','} for(unsigned t=0;t<64;++t){',1).replace('__syncthreads();','}',1)
    plan=re.sub(r'__builtin_amdgcn_readlane\\((?:lo|hi), [^)]+\\)', '(i<np?p.id[i]:-1)',plan)
    plan=plan.replace('__popcll','__builtin_popcountll')
    def ballot(match):
        expr=match.group(1)
        locals=''
        if 'lo ==' in expr: locals='int lo=l<36?p.id[l]:-1;'
        if 'hi ==' in expr: locals='int hi=l<np-36?p.id[36+l]:-1;'
        if 'slots' in expr: locals='unsigned slots=sh?64:r.slots(l%12);'
        if expr=='a == k': locals='unsigned a=l<36?p.count[l]:0;'
        if expr=='b == k': locals='unsigned b=l<np-36?p.count[l+36]:0;'
        return '([&](){uint64_t mask=0;for(unsigned l=0;l<64;l++){'+locals+'if('+expr+')mask|=1ull<<l;}return mask;})()'
    plan=re.sub(r'__ballot\\((.*?)(?=\\)(?:,|;|}))\\)',ballot,plan)
    tile=src[src.index('struct W {'):src.index('VJ_V_DEV bool compute')]
    tile=re.sub(r'asm volatile\(.*?;','',tile)
    # Simulate each cooperative loader at every barrier before consuming the panel.
    if name!='wave':
        tile=tile.replace('unsigned tt = t;', '',1).replace(', loader = tt >> 5', '; for(unsigned tt=0;tt<256;tt++){ unsigned loader = tt >> 5',1).replace('__syncthreads();','}',1)
    call='tile<S>(args,p,key,0);' if name=='wave' else 'Panel buf; tile<S>(args,p,key,0,&buf);'
    Path('shim.inc').write_text(codec+plan+tile+'\ntemplate<bool S> void run(Args& args, Plan& p,unsigned key){'+call+'}\n')
    sp.run(['nice','-n','15','g++','-std=c++20','-O2','-ffp-contract=off','-I'+str(K),'parity.cpp','-o','parity'],check=True)
    sp.run(['./parity'],check=True)
