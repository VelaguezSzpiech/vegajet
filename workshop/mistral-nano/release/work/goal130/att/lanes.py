from pathlib import Path
src=Path('full.hip').read_text()
mark='    auto* const prob=tile.p;\n    const auto* const sel=a.sel+t*2048+c*128;'
src=src.replace(mark,mark+'''
    // One resident index per key, duplicated across the two 32-lane halves.
    const unsigned myrow=sel[w+4*(l&31)];
    const float myscale=reinterpret_cast<const float*>(a.kv+size_t(myrow)*kKvRow+kVScaleOffset)[l>>5];''')
p=src.index('                unsigned k=first+w+4*j;')
q=src.index('            }',p)
src=src[:p]+'''                unsigned pos=__builtin_amdgcn_readlane(myrow,first/4+j);
                const auto* row=a.kv+size_t(pos)*kKvRow;
                bits[j]=load_value4(row,l);
                vs[j]=__shfl(myscale,first/4+j,32);
'''+src[q:]
Path('lanes.hip').write_text(src)
