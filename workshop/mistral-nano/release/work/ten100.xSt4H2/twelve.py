exec(open('eleven.py').read())
link('inln','inl2/v001.hsaco')
link('rf4','rf1/v000.hsaco');link('rf8','rf1/v001.hsaco')
sub('K("wavepick", "vj_m5n_pick")','K("rf8", "vj_m5n_pick")')
sub('K(i ? "vj_m5n_plan8" : "vj_m5n_plan4", "vj_m5n_group")','K(i ? "rf8" : "rf4", "vj_m5n_group")')
sub('    vjhsa::Kernel sp[80]', '    vjhsa::Kernel norm3072;\n    vjhsa::Kernel sp[80]')
sub('        s.recent=K(','''        s.norm3072=K("inln","norm3072");
        s.recent=K(''')
sub('static unsigned spmode=15,dwindow=128,peer=2;', 'static unsigned spmode=15,dwindow=128,peer=2,variant=0;')
sub('                (n=="attn_output.weight" && b.mixer!=\'G\'));','''                n=="attn_output.weight" || n=="indexer.attn_q_b.weight");''')
sub('            const bool up=g.flags==(vm::kSegCrelu2|vm::kSegQ8Out);','''            const bool up=g.flags==(vm::kSegCrelu2|vm::kSegQ8Out);
            if(g.flags==vm::kSegHNorm){
                if(a.m>30 || a.nseg!=1 || g.rows!=3072 || g.cols!=512 || !g.o_norm)
                    die("GDP output geometry");
                a.gdp.proj=reinterpret_cast<uint64_t>(s.norm_q);
                a.gdp.rec=reinterpret_cast<uint64_t>(s.norm_d);
                s.q.dispatch(s.split[2][2],a,true,a.m,1,1,128);
                a.seg[0].xq=s.norm_q;
                a.seg[0].xd=s.norm_d;
            }''')
sub('            unsigned h=2+v%24/4,splits=1u<<(v&3);','''            if(g.cols==512)v=m<=8?30:m<=13?42:m<=16?34:m<=20?38:42;
            if(variant==0 && g.cols!=3072 && g.cols!=512)v=(v&~3u)|2;
            if(variant==0 && g.cols==3072 && m<8)v=(v&~3u)|(a.gate_wgs&&a.router_wgs?2:3);
            unsigned h=2+v%24/4,splits=1u<<(v&3);''')
sub('                if(m>8 || !a.gate_wgs || !a.router_wgs){','''                if(variant==0){
                    if(a.gate_wgs && a.router_wgs)code=m==10||m==20||m==18?17:m==12||m==24?29:5;
                    else if(code%12<6)code=code/12*12+11-(code>=24);
                }
                if(variant==0 || m>8 || !a.gate_wgs || !a.router_wgs){''')
# The small-M fallback uses b7, b3. Existing modules supply both.
sub('                FastSet t(rows,2);','''                if(variant==0 && (!fast || rows<8)){
                    v=rows<=4?6:10;h=2+v/4;split=4;
                }
                FastSet t(rows,2);''')
sub('            s.q.dispatch(s.k.layernorm, mk::LayerNormArgs{s.h, b.qn_w, b.qn_b, s.xn, D, 1e-6f}, true, M);\n        }\n        const bool replay_gdp', '''            s.q.dispatch(b.idx_q.packed ? s.norm3072 : s.k.layernorm, mk::LayerNormArgs{s.h, b.qn_w, b.qn_b, s.xn, D, 1e-6f}, true, M);
        }
        const bool replay_gdp''')
sub('        if (select) gemv(s, true, s.xn, {{b.idx_q, s.iqf, mk::kIdxHeads * mk::kIdxDim}});\n        vm::Stage2FastKA', '''        if(select && b.idx_q.packed){
            FastSet ix(M,2);
            ix.add(b.idx_q,s.xn,nullptr,s.iqf,mk::kIdxHeads * mk::kIdxDim);
            launch(s,ix);
        } else if (select) gemv(s, true, s.xn, {{b.idx_q, s.iqf, mk::kIdxHeads * mk::kIdxDim}});
        vm::Stage2FastKA''')
sub('            if (!moe) return gemv(s, true, s.mixv, o, 4, norm);','''            if (b.o.packed) {
                FastSet output(M,2);
                output.add(b.o,s.mixv,nullptr,s.u,D,vm::kSegHNorm).o_norm=reinterpret_cast<const float*>(norm);
                launch(s,output);
                if (moe) s.q.dispatch(s.k.up,up,false,items,(b.hs+63)/64);
                return moe && !overlaps(b) ? experts_down(true) : void();
            }
            if (!moe) return gemv(s, true, s.mixv, o, 4, norm);''')
sub('                if(o_norm)die("unexpected output norm on strip GEMV");','''                if(o_norm) {
                    if(t || segs.size()!=1)die("narrow output geometry");
                    FastSet o(M,2);
                    o.add(segs[0].w,x,nullptr,segs[0].y,segs[0].stride,vm::kSegHNorm).o_norm=reinterpret_cast<const float*>(o_norm);
                    return launch(s,o);
                }''')
# No push on the reference run. Compare overlapped vs. unfused with the same four-way accumulation.
sub('                teacher(1,"w4_10");teacher(2,"w4_20");teacher(3,"w4_30");','''                peer=0;
                for(variant=0;variant<=1;++variant){
                    auto small=teacher(1,"w4_10");
                    auto two=teacher(2,"w4_20");
                    auto three=teacher(3,"w4_30");
                    fprintf(stderr,"WEIGHTS %u %zu %zu %zu\\n",variant,small,two,three);
                    if(std::min({small,two,three})>=634 || variant==1)break;
                }''')
sub('width,got,total,e.heat.paused_ms());\n                };', 'width,got,total,e.heat.paused_ms());\n                    return got;\n                };')
sub('                    peer=kind==4?0:kind==6?1:2;', '                    peer=kind==6?2:0;')
sub('                spmode=15;peer=2;dwindow=128;confidence=price=0;nano_suffix=false;', '                spmode=15;peer=0;dwindow=128;confidence=price=0;nano_suffix=false;')
sub('                    pm=kind==1||kind==3||kind==7;', '                    pm=kind==1||kind==3||kind==7;')
sub('d<3?d:2,false,false,stderr);\n                        measure_round','d<3?d:2,false,false,stderr);\n                        measure_round')
sub('price=d==4;confidence=d==4?.72:0;', 'price=d==4?2:0;confidence=d==4?.72:0;')
Path('twelve.cpp').write_text(s)
