from pathlib import Path
p=Path('linear.hip').read_text()
p=p.replace('#include "ops/kernels/m5n/vj_m5n_moe_m_body.hiph"','#define VJ_GEMV_ROWS 2\n#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"')
p=p.replace('void routed(const Args arg){','''void routed(const DownMixFastKA){
  const auto* ka=VJ_KERNARG(DownMixFastKA);
  if(blockIdx.x<ka->m)return mix_row(*(const AllreduceKA*)&ka->ar,*(const WriteMixKA*)&ka->mix,blockIdx.x);
  const auto& arg=*(const DownArgs*)&ka->down;
  const unsigned work=blockIdx.x-ka->m;''')
p=p.replace('const unsigned item=blockIdx.x/tiles,tile=blockIdx.x%tiles;','''const unsigned item=(MAJOR==1?work%ka->items:work/tiles),tile=(MAJOR==1?work/ka->items:work%tiles);''')
p=p.replace('if(nt==1)dotrow<1,2>', 'if(nt==1)dotrow<1,EXP_PREFETCH>').replace('else if(nt<=2)dotrow<2,2>','else if(nt<=2)dotrow<2,EXP_PREFETCH>')
Path('fuse.hip').write_text(p)
