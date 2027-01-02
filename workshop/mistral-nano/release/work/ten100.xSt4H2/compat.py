from pathlib import Path
src=Path('../../src/ops/kernels/m5n')
for fn in ['m5n_dev.hiph','vj_m5n_moe_m_body.hiph']:
 s=(src/fn).read_text()
 if fn=='m5n_dev.hiph':
    i=s.index('    const uint32_t sel = n &',s.index('uint32_t e2m1_i8(')); j=s.index('\n}',i)
    s=s[:i]+'''#ifdef M5N_EX8
    // Same MXFP4 values in the decode layout. The high bit selects +4.
    const uint32_t a = perm8(0x9084807eu, 0x7a787468u, n & 0x07070707u);
    const uint32_t twice = (a + (n & 0x08080808u)) ^ 0x80808080u;
    return (twice & 0x80808080u) | ((twice >> 1u) & 0x7F7F7F7Fu);
#else
''' + s[i:j]+'''
#endif'''+s[j:]
 else:
    s=s.replace('#ifdef M5N_EMU\n    return e2m1_i8(n);','#if defined(M5N_EMU) || defined(M5N_EX8)\n    return e2m1_i8(n);')
 Path('code/ops/kernels/m5n/'+fn).write_text(s)
