from pathlib import Path
src=Path('../../src/ops/kernels/m5n/vj_m5n_compact.hip').read_text()
a=src.index('    const unsigned item = work / tiles')
b=src.index('    const auto& it =',a)
src=src[:a]+'''    const unsigned tile=work%tiles;
#if UP
    const unsigned span=gridDim.x/tiles;
#else
    const unsigned span=(gridDim.x-ka->m)/tiles;
#endif
    const unsigned count=arg.nitems[0];
    for(unsigned item=work/tiles;item<count;item+=span){
''' +src[b:]
src=src[:src.rindex('}\n#endif')] + '''        if(item+span>=count)break;
        __syncthreads();
    }
}
#endif
'''
for width in (1,2,4,8):src=src.replace('dotrow<%d, 2>'%width,'dotrow<%d, STRIP>'%width)
Path('pulse.hip').write_text(src)
from json import dumps
import re
for side in ('up','down'):
 text=Path('tblocked').read_text().replace('blocked.hip','pulse.hip').replace('spartabi',side+'pulseabi')
 text=text.replace('-DUP=1','-DM5N_ROUTE_UP=1' if side=='up' else '-DM5N_PULSE=1')
 text=re.sub(r'--grid [^ ]+', '--grid \'{"M5N_GROUP":[4,8],"STRIP":[1,2,3]}\'',text)
 Path('tpulse'+side).write_text(text)
 Path(side+'pulseabi').write_text('vj_m5n_compact_'+side+'='+('72' if side=='up' else '352')+'\n')
