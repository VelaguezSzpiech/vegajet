from pathlib import Path
for k in 'qp':
 f=Path(k+'.hip')
 s=f.read_text()
 pos=s.index('    auto dot =')
 pos=s.index('\n',pos)
 s=s[:pos]+'''
        float xscale[R];
        uintptr_t scale_ptr = (uintptr_t)(g.xq + 1024 + from*4 + u*1152);
        VJ_OPAQUE_S(scale_ptr);
        __builtin_memcpy(xscale, VJ_GLOBAL_PTR(const float, scale_ptr), R*4);''' +s[pos:]
 s=s.replace('*(const float*)(g.xq + 1024 + (from + r) * 4 + u * 1152)','xscale[r]').replace('*(const float*)(g.xq+1024+(from+r)*4+u*1152)','xscale[r]')
 f.write_text(s)
