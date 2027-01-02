from pathlib import Path
import os
s=Path('../int8/cpu.cpp').read_text()
s=s.replace('#include "row_codec.hpp"', '''// SPDX-License-Identifier: AGPL-3.0-only
// CPU check of both row formats, including half-wave folds and epoch reuse.
#include "ops/kernels/m5n/vj_m5n_row_codec.hpp"''')
s=s.replace('using namespace row8;', '''using namespace vegajet::m5n::row8;
template <unsigned threads> struct Test {
using L=Layout<threads>;
static constexpr unsigned width=L::width, stride=L::stride, scale_offset=L::scale_offset, flag_offset=L::flag_offset;
static constexpr unsigned waves=threads/64;''')
s=s.replace('int main(){','void check(){').replace('for(unsigned i=0;i<16;i++) a[i]=a[64*i];','for(unsigned i=0;i<waves;i++) a[i]=a[64*i];')
s=s.replace('for(unsigned d:{8,4,2,1}) fold(d,16);','for(unsigned d=waves/2;d;d/=2)fold(d,waves);').replace('for(unsigned i=1;i<16;i++)','for(unsigned i=1;i<waves;i++)')
s=s.replace('x[2175]','x[width-1]').replace('2048+i','2*threads+i').replace('i=3076;', 'i=scale_offset+4;')
s=s[:s.index('    std::printf("PASS')]+'''assert(count>0 && over>0 && maxerr>0 && std::isfinite(sse/ref2));
}
};
int main(){
 Test<256>().check();
 Test<1024>().check();
 std::puts("PASS INT8 latent and full rows, M9..30, rank order, sentinels, epochs 65534..65539");
}
'''
(Path(os.environ['S'])/'tests/test_m5n_row_codec.cpp').write_text(s)
