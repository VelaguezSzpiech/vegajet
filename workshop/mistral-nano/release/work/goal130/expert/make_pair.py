from pathlib import Path
import os
b=Path(os.environ['B'])
s=(b/'follow/down/paired.hip').read_text()
s=s.replace('// Drop-in for fan.hip v011 only: compact verify, 8-slot plan, 1024 threads.','// Wide fused row exchange, one read per row, hs=1344/1376, nchunk=1.')
a=Path('rowdown.hip').read_text()
a=a[a.index('static_assert'):a.index('\n#endif\n// Four adjacent')]
a=a.replace('    const unsigned t = blockIdx.x;','    __builtin_assume(k->mix.nreads==1 && k->mix.u2==nullptr);\n    const unsigned t = blockIdx.x;')
s=s.replace('struct Acts {',a+'\nstruct Acts {')
i=s.index('    if (blockIdx.x < ka->m)')
j=s.index('    const auto& arg =',i)
s=s[:i]+'''    if(blockIdx.x<ka->m)return compact_rows(ka);
'''+s[j:]
Path('pairrows.hip').write_text(s)
