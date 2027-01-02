from pathlib import Path
import re
bank=Path('bank')
source=Path('../../src')
t=bank/'tools/m5n'
kern=bank/'ops/kernels/m5n'
kern.mkdir(parents=True,exist_ok=True)
def write(stem,txt):
 (kern/('vj_m5n_'+stem+'.hip')).write_text(txt.rstrip()+'\n')
def cut(s,a,b,k=''):
 return s[:s.index(a)]+k+s[s.index(b,s.index(a)):]
def get(n):
 return Path(n+'.hip').read_text()
def single(s,tag,then):
 close=s.index('#endif',s.index(tag))
 start=s.index(tag)
 branch=s.find('#else',start,close)
 keep=s[s.index('\n',start)+1:branch if branch>0 else close] if then else (s[branch+6:close] if branch>0 else '')
 return s[:start]+keep+s[close+7:]
a=get('axis')
b=get('blocked')
a=single(single(a,'#if COLS>1',False),'#if PIPE',False)
for tag,z in (('#if !LOW',False),('#if TWODOT',False),('#if LOW',True),('#if PIPE',False)):
 b=single(b,tag,z)
for z in [a,b]:
 assert z[:z.index('    const unsigned n0=')]==b[:b.index('    const unsigned n0=')]
 assert z[z.index('void collapse'):]==b[b.index('void collapse'):]
start='    const unsigned n0='
end='\nextern "C" __global__'
def body(s):return s[s.index(start):s.index(end,s.index(start))].rstrip().rstrip('}')
s=a[:a.index(start)]+'''#ifdef M5N_INLINE_SCALES
    // Fixed activation stride lets all lanes issue uniform scalar reads.
'''+body(a).rstrip()+'\n#else\n'+body(b).rstrip()+'\n#endif\n}'+a[a.index(end,a.index(start)):]
s=s.replace('constexpr unsigned COR=4*R;', 'constexpr unsigned COLS=1;')
s=s.replace('    unsigned b=blockIdx.x;', '    constexpr unsigned RB=8;\n    unsigned b=blockIdx.x;')
write('strip',s.replace('TWODOT?0:p','p').replace(',aux[COLS][R]={}',''))
s=get('fan').replace('#define BLOCK UPBLOCK','#define BLOCK 256')
s=re.sub(r'#elif PLANAR == 2\n.*?#else\n','#else\n',s,flags=re.S).replace('#if PLANAR == 1','#if M5N_GROUP == 8')
s=single(single(s,'#if PLANAR == 2',False),'#if EXTRA == 3',False)
s=single(s,'#if EXTRA == 6',True)
s=s.replace('#define UP 1','#define UP 1\n#define STRIP (M5N_GROUP == 8 ? 1 : 2)').replace('#define UP 0','#define UP 0\n#define STRIP 2')
# Keep the plan entry points in the existing source. All packed group-8 launches use 16-byte reads.
write('compact',s)
s=get('rf')
s=cut(s,'// Route-fast','//   * Each lane','// Routing and grouping for compact expert records.\n').replace('// Group changes vs route.hip:', '// Group dispatch')
write('route',s)
for a,b in [('front','fastmtp'),('running','mtpring'),('norm3072','inline'),('short','short')]:
 write(a,get(b).replace('"tail.hiph"','"ops/kernels/vj_gemv_q8_body.hiph"'))
(kern.parent/'vj_gemv_q8_body.hiph').write_text(Path('tail.hiph').read_text())
s=get('wave4/dense/vj_m5n_gemm_q8')
# N32-aware GEMM also reads row-major weights when sk bit 31 is clear.
start=s.index('#ifdef M5N_GEMM_WIDE',s.index('}  // namespace\n',s.index('router_gemm_sk4_pp_core')))
end=s[start:]
s=s[:start]+'''#ifdef M5N_N32_ONLY
#ifdef M5N_GEMM_WIDE
'''+get('prwide')[get('prwide').rindex('}  // namespace\n')+len('}  // namespace\n'):].rstrip()[:-1]+'''#else
'''+get('pr32')[get('pr32').rindex('}  // namespace\n')+len('}  // namespace\n'):].rstrip()[:-1]+'''#endif
#else
'''+end
s=s[:s.rindex('}')]+'#endif\n'+s[s.rindex('}'):]
write('gemm_q8',s)
ab=(Path('pq/tools/m5n/compact_abi.txt').read_text().rstrip()+'\n')
(t/'compact_abi.txt').write_text(ab+''.join(Path(n+'abi').read_text().strip()+'\n' for n in ('front','ring','spart','inline','pr32','prwide','short')))
run="""    for name in rf4 rf8 head8 ring inln short pr32 prwide b2 b3 b6 b7 b9 b10 b11 b30 b34 b38 b42 a5 a11 a17 a21 a23 a29 a34; do
        flags="-DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30"
        case "$name" in
            rf*) k=route; flags="$flags -DM5N_GROUP=${name#rf}";;
            head8) k=front;;
            ring) k=running;;
            inln) k=norm3072; flags="$flags -DUNROLL=4 -DOUTPUT=4";;
            short) k=short; flags="$flags -DVJ_Q8_BLOCKED_N=16";;
            pr*) k=gemm_q8; flags="$flags -DM5N_N32_ONLY"; if [ "$name" = prwide ]; then flags="$flags -DM5N_GEMM_WIDE"; fi;;
            a*|b*)
                k=strip
                v=${name:1}
                if [ "${name:0:1}" = a ]; then
                    flags="$flags -DM5N_INLINE_SCALES -DGENERIC=0 -DROWS=$((4+v/12)) -DSPLIT_K=$((v%12 < 6 ? 4 : 8)) -DLOCK=$((v%3))"
                else
                    flags="$flags -DGENERIC=$((v>=24)) -DROWS=$((2+v%24/4)) -DSPLIT_K=$((1<<(v%4)))"
                fi;;
        esac
        n=long20_$name
"""
orig=Path('pq/tools/m5n/build_engine.sh').read_text()
run+=orig[orig.index('        d="$src/ops/kernels/m5n"\n',orig.index('    for name in plan4')):orig.index('    long_flag="$long_flag -mssse3"')].replace('$flags -DM5N_LONG_SWARM -I','$flags -I')
orig=orig.replace('    for name in plan4 plan8 up4 up8 down4 down8','    for name in up4 up8 down4 down8')
orig=orig.replace('            plan*) k=compact; flags="$flags -DM5N_GROUP=${name#plan} -DM5N_ROUTE_PLAN";;\n','')
orig=orig.replace('    long_flag="$long_flag -mssse3"',run+'    long_flag="$long_flag -mssse3"')
(t/'build_engine.sh').write_text(orig)
