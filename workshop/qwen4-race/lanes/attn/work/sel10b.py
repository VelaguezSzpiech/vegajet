from pathlib import Path
p=Path('work')
s=(p/'sel10.inc').read_text().replace('vj_q4_sel10_','vj_q4_sel10b_')
s=s.replace('    uint32_t vals[32];','''    uint32_t vals[32];
#if defined(Q4_EMU) || !defined(__HIP_DEVICE_COMPILE__)
#define BREAK10(x) ((void)0)
#else
#define BREAK10(x) asm volatile("" : "+v"(x))
#endif''')
s=s.replace('uint32_t v=vals[i],bin=(v>>shift)&last;', '''BREAK10(vals[i]);
            uint32_t v=vals[i],bin=(v>>shift)&last;''').replace('if(t*32+i<nb&&(v&mask)==prefix)atomicAdd(&hist[last-bin],1u);','''uint32_t limit=nb-t*0;
            BREAK10(limit);
            if(t*32+i<limit&&(v&mask)==prefix)atomicAdd(&hist[last-bin],1u);''')
s=s.replace('        greater|=uint32_t(vals[u]>prefix)<<u;', '        BREAK10(vals[u]);\n        greater|=uint32_t(vals[u]>prefix)<<u;').replace('        equal|=uint32_t(vals[u]==prefix)<<u;', '        equal|=uint32_t(vals[u]==prefix)<<u;\n        BREAK10(greater);BREAK10(equal);')
(p/'sel10b.inc').write_text(s)
(p/'sel10b.run').write_text((p/'sel10.run').read_text().replace('vj_q4_sel10_','vj_q4_sel10b_'))
(p/'sel10b.cpp').write_text((p/'sel10.cpp').read_text().replace('sel10.','sel10b.'))
