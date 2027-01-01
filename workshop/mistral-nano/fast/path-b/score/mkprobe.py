from pathlib import Path
src=Path('../../agents/bscore')
s=(src/'bscore_probe.cpp').read_text()
s=s.replace('inspect_co_elf(opt.candidate, kKernelSym)','inspect_co_elf(opt.candidate, (getenv("RESEGMENT")?"vj_m5n_packed_score":kKernelSym))').replace('hipModuleGetFunction(&fn_cand, mod_cand, kKernelSym)','hipModuleGetFunction(&fn_cand, mod_cand, (getenv("RESEGMENT")?"vj_m5n_packed_score":kKernelSym))')
s=s.replace('                    void* params[] = {&ka_local};','''                    unsigned gx=M;
                    if(fn==fn_cand && getenv("RESEGMENT") && !fine){
                        gx=0;
                        for(unsigned row=0; row<M; ){
                            unsigned sub=std::min<unsigned>(3,M-row);
                            if(gx>=10) die("subrun overflow");
                            ka_local.rows.run[gx++]=row|(sub<<8u);
                            row+=sub;
                        }
                        ka_local.rows.runs=gx;
                    }
                    void* params[] = {&ka_local};''').replace('hipModuleLaunchKernel(fn, M, gy,','hipModuleLaunchKernel(fn, gx, gy,')
assert s.count('RESEGMENT')>=3
Path('bscore_probe.cpp').write_text(s)
for n in ('flush_l2.hip','build.sh'):
 Path(n).write_bytes((src/n).read_bytes())
p=Path('flush_l2.hip')
p.write_text(p.read_text().replace('a.dst[i] = v;', '''const uint4 prior=a.dst[i];
        a.dst[i]=make_uint4(prior.x+v.w,prior.y^v.z,prior.z+v.y,prior.w^v.x);'''))
p=Path('bscore_probe.cpp')
lines=p.read_text().splitlines()
for j,l in enumerate(lines):
 if 'hipMalloc' in l and 'd_flush' in l:
  lines.insert(j+1,'    if (opt.mode == "ab") HIP_CHECK(hipMemset(d_flush,0,opt.flush_bytes));')
  break
else:raise ValueError('missing flush initialization')
p.write_text('\n'.join(lines)+'\n')
