from pathlib import Path
src=Path('axis.hip').read_text()
a=src.index('        uint4 xa[R]')
b=src.index('#if COLS>1',a)
z=src[a:b]
z=z.replace('uint4 xa[R],xb[R];float xs[R];','constexpr unsigned T=R/2;uint4 xa[T],xb[T];float xs[T];').replace('int p[R]','int p[T]').replace('r<R;','r<T;').replace('xq+r*qs','xq+(r+base)*qs').replace('xq+K+r*qs','xq+K+(r+base)*qs').replace('acc[j][r]', 'acc[j][r+base]')
z='''#pragma unroll
        for(unsigned base=0;base<R;base+=R/2) {
'''+z+'''            VJ_SCHED_BARRIER();
            asm volatile("" ::: "memory");
        }
'''
src=src[:a]+z+src[b:]
Path('doubletile.hip').write_text(src)
Path('tdouble').write_text(Path('tall').read_text().replace('axis.hip','doubletile.hip').replace('[7,8,9,10]','[8,10,12]'))
