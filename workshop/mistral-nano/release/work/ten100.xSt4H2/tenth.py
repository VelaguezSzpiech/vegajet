exec(open('ninth.py').read())
def span(a,b,repl):
 global s
 i=s.index(a);j=s.index(b,i)
 s=s[:i]+repl+s[j:]
def link(mod,fn):
 p=Path('ship/long20_'+mod+'.co')
 src=Path(fn).resolve(strict=True)
 if p.exists(): assert p.resolve()==src
 else:p.symlink_to('../'+fn)
for v in [1,2,3,6,7,8,9,10,11,12,30,31,34,35,38,39,42]:
 link('b'+str(v),'blk1/v%03d.hsaco'%v)
for name,fn in [('short','tail5/v001'),('pr32','pr322/v000'),('prwide','prwide2/v000'),('push5','push1/v005'),('push7','push1/v007'),('pull','pull1/v000')]:
 link(name,fn+'.hsaco')
sub('struct Mat {  // planar Q8 matrix on a card','struct Mat {  // Q8 with separate code and scale planes')
sub('    uint32_t rows = 0, cols = 0;\n};\nstruct Kernels {','    uint32_t rows = 0, cols = 0;\n    bool packed = false;\n};\nstruct Kernels {')
span('    vjhsa::Kernel sp[3][24]','    float* tmp;', '''    vjhsa::Kernel sp[44],red[44],packed32[4],packedwide[2],short_set,push[2],pull;
''')
sub('            s.trans=(uint8_t*)s.q.alloc(1248ull<<20);\n','')
span('        for (auto v:{2,3,4,6','        for (int i = 0; i < 2; ++i) {\n            s.group','''        for(int v:{1,2,3,6,7,8,9,10,11,12,30,31,34,35,38,39,42}){
            std::string mod="b"+std::to_string(v);
            s.sp[v]=K(mod.c_str(),"tile2d");s.red[v]=K(mod.c_str(),"collapse");
        }
        s.recent=K("ring","recent_ids");
        s.front=K("head8","batch_front"); s.pair=K("head8","batch_pick");
        s.short_set=K("short","short_set");
        s.push[0]=K("push5","push");s.push[1]=K("push7","push");s.pull=K("pull","pull");
        s.packed32[0]=K("pr32","vj_m5n_gemm_q8_32x32");
        s.packed32[1]=K("pr32","vj_m5n_gemm_q8_32x32_crelu2_q8");
        s.packed32[2]=K("pr32","vj_m5n_gemm_q8_32x32_splitq8");
        s.packed32[3]=K("pr32","vj_m5n_gemm_q8_32x32_sk");
        s.packedwide[0]=K("prwide","vj_m5n_gemm_q8_wide");
        s.packedwide[1]=K("prwide","vj_m5n_gemm_q8_wide_sk");
''')
sub('    static Mat row_slice(','''    // Transpose one 32-output strip at a time in the loader's staging buffer.
    // Output slices keep their usual byte offset. There is only one device copy.
    Mat upload_q8(Rank& s, Loader::Q8& w, bool packed) {
        if(!packed)return mat(s,w);
        const unsigned K=w.cols;
        if(!K || K>4096 || K%32 || w.rows%32 || w.q.size()!=size_t(w.rows)*K ||
           w.d.size()!=w.q.size()/32)die("unpackable Q8 matrix");
        std::vector<int8_t> codes(32*K);
        std::vector<uint16_t> scales(K);
        for(unsigned base=0;base<w.rows;base+=32){
            auto* q=w.q.data()+size_t(base)*K;
            auto* d=w.d.data()+size_t(base)*(K/32);
            for(unsigned n=0;n<32;n++){
                for(unsigned j=0;j<K/16;j++)memcpy(&codes[16*(j*32+n)],q+n*K+16*j,16);
                for(unsigned j=0;j<K/32;j++)scales[j*32+n]=d[n*(K/32)+j];
            }
            memcpy(q,codes.data(),32*K);memcpy(d,scales.data(),2*K);
        }
        auto a=mat(s,w);
        a.packed=true;
        return a;
    }
    static Mat row_slice(''')
sub('        return {m.q + size_t(r0) * m.cols, m.d + size_t(r0) * (m.cols / 32u), rows, m.cols};','''        if(m.packed && (r0%32 || rows%32))die("misaligned Q8 slice");
        return {m.q + size_t(r0) * m.cols, m.d + size_t(r0) * (m.cols / 32u), rows, m.cols, m.packed};''')
sub('Mat concat_rows(Rank& s, const std::vector<Loader::Q8>& parts)','Mat concat_rows(Rank& s, const std::vector<Loader::Q8>& parts, bool packed)')
sub('        return mat(s, out);\n    }\n\n    void load_block','        return upload_q8(s, out, packed);\n    }\n\n    void load_block')
span('        auto trans=[&]','        auto F = [&](const std::string& n)', '''        const bool proj=i!=vm::kMtpBlock;
        auto Q = [&](const std::string& n) {
            auto weights=L.q8(p+n);
            const bool packed=proj && (n=="ffn_up.weight" || n=="ffn_up_shexp.weight" ||
                n=="ffn_down.weight" || n=="ffn_latent_down.weight" ||
                (n=="attn_output.weight" && b.mixer!='G'));
            return upload_q8(s,weights,packed);
        };
''')
s=''.join(row for row in s.splitlines(True) if 'if(proj){trans(b.q,mq)' not in row and 'if(mtp)fprintf(stderr,"packed ' not in row)
for end in ('mog','mik'):sub('concat_rows(s, {mq, mk_, mv_, '+end+'});','concat_rows(s, {mq, mk_, mv_, '+end+'},proj);')
sub('            b.down_lat = mat(s, m);trans(b.down_lat,m);','            b.down_lat=upload_q8(s,m,proj);')
span('            auto vocab=L.q8("output.weight");','            s.embd = mat(s, L.q8', '''            auto vocab=L.q8("output.weight");
            if(vocab.rows>87392 || vocab.cols!=D)die("head shards");
            s.out=upload_q8(s,vocab,!draft_map.empty());
''')
sub('        const uint32_t sk = choose_sk(w.rows, w.cols, M);','''        const uint32_t sk = choose_sk(w.rows, w.cols, M);
        const uint32_t layout=w.packed?0x80000000u:0u;
        if(w.packed && mt>1)die("strip GEMM requires at most 32 rows");''')
sub('w.cols, M, x_ld, y_ld, 1u};','w.cols, M, x_ld, y_ld, layout|1u};')
sub('s.q.dispatch(kn, a, bar, mt, nt, 1u, 128u);','s.q.dispatch(w.packed?(opt.pre_gemm && epi==0?s.packedwide[0]:s.packed32[epi]):kn, a, bar, mt, nt, 1u, 128u);')
sub('w.cols, M, x_ld, w.rows, sk};','w.cols, M, x_ld, w.rows, layout|sk};')
sub('s.q.dispatch(l2w ? s.k.gemm32_sk_l2', 's.q.dispatch(w.packed?(opt.pre_gemm?s.packedwide[1]:s.packed32[3]):l2w ? s.k.gemm32_sk_l2')
sub('uint32_t wgs, lds; };','uint32_t wgs, lds; bool packed; };')
sub('        a.rg = rg;\n        a.scale','        a.rg = rg;\n        p.packed=segs[0].w.packed;\n        a.scale')
sub('            const uint32_t per = ops::gemv_q8_fused_rows_per_group(g.w.cols) * a.rg;', '''            if(p.packed!=g.w.packed)die("mixed GEMV layouts");
            const uint32_t per = p.packed ? 16 : ops::gemv_q8_fused_rows_per_group(g.w.cols) * a.rg;''')
sub('            if (!o_norm) {','''            if(p.packed) {
                if(o_norm)die("unexpected output norm on strip GEMV");
                vm::GemvSetKA one{};
                one.g[0]=p.a;
                if(act)one.g[0].accumulate=ops::kGemvCrelu2;
                for(auto& end:one.end)end=p.wgs;
                one.m=p.a.m;
                s.q.dispatch(s.short_set,one,bar&&!t,p.wgs,1,1,256,p.lds);
                continue;
            }
            if (!o_norm) {''')
sub('        bool f32 = false;\n        void add(GemvPart','        bool f32 = false, packed = false;\n        void add(GemvPart')
sub('            a.g[ng++] = p.a;','''            if(ng && packed!=p.packed)die("mixed GEMV set");
            packed=p.packed;
            a.g[ng++] = p.a;''')
sub('s.q.dispatch(M > 1 ? (t.f32 ?', 's.q.dispatch(t.packed?s.short_set:M > 1 ? (t.f32 ?')
sub('        FastSet(uint32_t m, uint32_t rg)', '        bool packed=false;\n        FastSet(uint32_t m, uint32_t rg)')
sub('            wgs += vm::fast_wgs(w.rows, w.cols, a.rg);','''            if(a.nseg && packed!=w.packed)die("mixed verify layouts");
            packed=w.packed;
            wgs += vm::fast_wgs(w.rows, w.cols, a.rg);''')
sub('            if (M > 4) {\n                // Only the m latent', '            if (M > 4 || b.up.packed) {\n                // Only the m latent')
sub('                t.a.seg[0] = l.up;', '                t.a.seg[0] = l.up;\n                t.packed=b.up.packed;')
span('        if(lane_step && spmode && t.a.m>=9', '        // Pair adjacent M tiles', '''        if(t.packed) {
            auto a=t.a;
            const auto& g=a.seg[0];
            const bool up=g.flags==(vm::kSegCrelu2|vm::kSegQ8Out);
            const unsigned m=a.m;
            unsigned v;
            if(g.cols==3072) {
                if(a.gate_wgs)v=!a.router_wgs?11:m<=8?3:m<=10?7:10;
                else if(a.router_wgs)v=m<=8?2:m<=10?7:m<=16?10:11;
                else if(g.rows==4096)v=m>=25?9:11;
                else v=m<=10?7:11;
            }else if(g.cols==1536)v=m<=10?35:m<=16?34:38;
            else if(g.cols==4096)v=m>=12&&m<=16?42:m>24||m<=8?35:34;
            else v=m<=4?30:m<=10?35:m<=16?38:m<=23?39:42;
            const unsigned h=2+v%24/4,splits=1u<<(v&3);
            if(a.gate_wgs)a.gate_wgs=a.gdp.nh*((m+3)/4);
            a.router_wgs*=(m+7)/8;
            unsigned end=a.gate_wgs+a.router_wgs,endr=0,space=0;
            for(unsigned j=0;j<a.nseg;j++){
                auto& seg=a.seg[j];
                seg.y_xd=s.tmp+space;
                space+=seg.rows*m*splits;
                seg.y_q_cols=(endr+=(seg.rows+255)/256);
                seg.wg_end=(end+=((seg.rows+63)/64*((m+h-1)/h)*splits+3)/4);
            }
            if(space>30*4*87392)die("partial buffer");
            s.q.dispatch(s.sp[v],a,!(up&&g.rows!=4096),end);
            if(splits>1)s.q.dispatch(s.red[v],a,true,endr,m);
            if(up)s.q.dispatch(s.ep,t.a,true,(g.rows+255)/256,m);
            return;
        }
''')
sub('                const unsigned v=rows<=4?0:2, split=1u<<v;', '''                const unsigned v=rows<=4?8:rows<8?6:rows==8?1:(rows==10||rows==20)?12:10;
                const unsigned split=1u<<(v&3),h=2+v/4;''')
sub('((w.rows+63)/64)*((rows+3)/4)*split','((w.rows+63)/64)*((rows+h-1)/h)*split')
s=s.replace('s.sp[1][v]','s.sp[v]').replace('s.red[1][v]','s.red[v]')
Path('tenth.cpp').write_text(s)
link('wavepick','route1/v001.hsaco')
sub('s.pick = K("vj_m5n_plan8", "vj_m5n_pick");','s.pick = K("wavepick", "vj_m5n_pick");')
sub('static unsigned spmode=15,dwindow=256;', '''static unsigned spmode=15,dwindow=128,peer=2;
struct Push {const int8_t* w;const uint16_t* d;const int8_t* x;const float* xs;vm::AllreduceKA ar;unsigned cols,m;};
static_assert(sizeof(Push)==176);''')
sub('        if (ffn) {\n            for (auto& s : r) {\n                Block& b = blk(s);\n                if (fast) {','''        if (ffn) {
            const bool early=peer && fast && index>=0 && M>=24 && !ar_system;
            if(early){++seq;count_cells(mix_layout(M));}
            for (auto& s : r) {
                Block& b = blk(s);
                if (fast) {''')
sub('                    t.add(down, s.fxq, s.fxd, s.part, D);\n                    launch(s, t);','''                    t.add(down, s.fxq, s.fxd, s.part, D);
                    if(early){
                        const unsigned k=&s-r, h=M<=24?4:5;
                        const auto a=cell_args(ar_args(k,s.part,M*D),mix_layout(M));
                        const bool prev=s.q.fence_all;
                        if(peer==2)s.q.fence_all=true;
                        s.q.dispatch(s.push[h-4],Push{down.q,down.d,s.fxq,s.fxd,a,down.cols,M},
                                     true,16*((M+h-1)/h),1,1,768);
                        s.q.fence_all=prev;
                    }else launch(s,t);''')
sub('            if (merged())\n                exchange_mix(&Rank::part, [&](Rank& s) {\n                    Block& b = blk(s);','''            if(early){
                for(unsigned k=0;k<R;++k){
                    auto& s=r[k]; auto& b=blk(s);
                    const auto a=cell_args(ar_args(k,s.part,M*D),mix_layout(M));
                    const bool prev=s.q.fence_all;
                    if(peer==2)s.q.fence_all=true;
                    s.q.dispatch(s.pull,vm::MixFastKA{a,open_args(s,&b.ffn_write,s.part,nullptr,uint32_t(index+1))},true,M,1,1,1024);
                    s.q.fence_all=prev;
                }
            }else if (merged())
                exchange_mix(&Rank::part, [&](Rank& s) {
                    Block& b = blk(s);''')
span('                spmode=15;\n                teacher(1,"rg10")','                    for(auto& r:e.r)r.q.set_profile(pm);','''                spmode=15;dwindow=128;peer=2;headmode=3;
                teacher(1,"w4_10");teacher(2,"w4_20");teacher(3,"w4_30");
                for(int n:{10,8})for(int kind=0;kind<22;kind++){
                    if(n==8&&!(kind==0||kind==1||kind==2||kind==3||kind==5||kind==7||kind==9||kind==10||kind==14||kind==15||kind==17))continue;
                    e.flush();
                    force_width=kind>=1&&kind<=7;
                    int depth=kind<=1?0:kind==2||kind==3||kind==8||kind==10?1:kind>=20?3:2;
                    dwindow=kind==8||kind==9||kind==19?256:128;
                    headmode=3;
                    peer=kind==4?0:kind==6?1:2;
                    price=kind==14||kind==15||kind==16||kind==17||kind==21;
                    confidence=kind==12||kind==15?.57:kind==13||kind==17||kind==20?.72:kind==16?.64:kind==18||kind==19?.8:0;
                    pm=kind==1||kind==3||kind==7;measure_round=true;
''')
sub('                spmode=15;dwindow=128;confidence=price=0;nano_suffix=false;', '                spmode=15;peer=2;dwindow=128;confidence=price=0;nano_suffix=false;')
sub('                    for(int d:{0,1,2}) {','''                    for(int d:{0,1,2,3,4}) {
                        e.flush();force_width=d==2;price=d==4;confidence=d==4?.72:0;
                        measure_round=true;''')
sub('                        serve_lanes(e,part,lanes,eos_list,32,d,false,false,stderr);', '''                        for(auto& q:part)q.max_new=64;
                        serve_lanes(e,part,lanes,eos_list,32,d<3?d:2,false,false,stderr);
                        measure_round=force_width=false;''')
sub('                serve_lanes(e,test,lanes,eos_list,32,1,false,false,stderr);\n\n                return 0;', '''                serve_lanes(e,test,lanes,eos_list,32,2,false,false,stderr);
                test=prose;
                shorter(8192,"",true);shorter(143456,"../packed/lane0.prefix",true);
                return 0;''')
Path('tenth.cpp').write_text(s)
