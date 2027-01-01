def one(t,a,b,n=1):
    assert t.count(a)==n,(a[:100],t.count(a)); return t.replace(a,b)
f='stg/core/ds41_iq1m_tile.hpp';t=open(f).read()
t=one(t,'engram_cap=0; // rows of a tile, per-card own, chunk caps\n','engram_cap=0; // rows of a tile, per-card own, chunk caps\n    unsigned pack=0; // room for packed 8-bit inputs, set before set(): 1 the Q5_K products, 2 the routed experts\n')
t=one(t,'pctx2=0,poa2=0,pex,px,psea; //','pctx2=0,poa2=0,pex=0,px=0,psea=0,pxg=0; //')
t=one(t,'of the second set), ex, x and sea,','of the second set), ex, x, sea and xg,')
t=one(t,' px=take(packed(T,H)); psea=take(packed(T,1024)); end=',' if (pack&1) { px=take(packed(T,H)); psea=take(packed(T,1024)); } if (pack&2) pxg=take(packed(W,H)); end=')
t=one(t,' pex=take(packed(E,2048)); end=',' if (pack&1) pex=take(packed(E,2048)); end=')
t=one(t,'        at=base+(twin?2:1)*strip; pqa=','        if (pack&1) { at=base+(twin?2:1)*strip; pqa=')
t=one(t,'poa2=take(packed(A,3072)); } bytes=std::max(bytes,at);','poa2=take(packed(A,3072)); } bytes=std::max(bytes,at); }')
t=one(t,'uint64_t pqa,pctx,poa,pctx2','uint64_t pqa=0,pctx=0,poa=0,pctx2')
t=one(t,'d8_gu=16, d8_dn=32, d8_all=63 };','d8_gu=16, d8_dn=32, d8_q5k=63, d8_q1=64, d8_iq1s=128, d8_all=255 };')
t=one(t,'{"dn_q5k_k16",d8_dn}};','{"dn_q5k_k16",d8_dn},{"gu_q1_0_mix",d8_q1},{"gu_iq1s_mix",d8_iq1s}};')
t=one(t,'const uint64_t T=at.cap,A=at.attn_cap,E=at.engram_cap;\n        const struct { uint64_t bank,row,rows,to; } z[]={','const uint64_t T=at.pack&1?at.cap:0,A=at.pack&1?at.attn_cap:0,E=at.pack&1?at.engram_cap:0,W=at.pack&2?at.wave_cap:0;\n        const struct { uint64_t bank,row,rows,to; } z[]={{at.xg,kHiddenPad*4ull,W,at.pxg},')
t=one(t,'"q5d_gu","q5d_dn"}','"q5d_gu","q5d_dn","gu_q1_0_d8","gu_iq1s_d8"}')
t=one(t,'''{from[1],from[2],from[3],from[4],from[5]},vegajet::ds41_iq1m_tile::kMagic};
''','''{from[1],from[2],from[3],from[4],from[5]},vegajet::ds41_iq1m_tile::kMagic};
        if (dot8&d8_bit(name.c_str())) {
            unsigned end=0; const unsigned nc=pairs[0].cols;
            for (unsigned k=0;k<5;k++) for (unsigned i=from[k];i<from[k+1];i++) { const unsigned K=16u>>k,f=pairs[2*i].first; end=std::max(end,f+K); if (f%16+K>16 || pairs[2*i].cols!=nc || pairs[2*i].rows%lanes) { why="8-bit product: job across two blocks"; return false; } }
            a.x=shadow(r,x,unsigned(xs/4),nc,up16(end)); if (!pack8(b,r,x,unsigned(xs/4),nc,a.x,up16(end),1,0,wait)) return false;
            return launch(b,r,"vj_ds41_tile_"+name.substr(0,name.size()-3)+"d8",2*((most+lanes-1)/lanes),n,1,lanes,a,true);
        }
''')
t=one(t,'''        const unsigned shared=(n+15)/16;
        ram::Batch hold''','''        if (mix_gu && ((c.dot8&T::d8_q1 && lp.gate_type==uint32_t(GgmlType::Q1_0)) || (c.dot8&T::d8_iq1s && lp.gate_type==uint32_t(GgmlType::IQ1_S)))) {
            // Packed inputs lie in blocks of 16 rows: sort the rows of a wave by the size of their job, so that no job crosses a block. Same jobs, same tokens, same order of the sums.
            std::vector<uint32_t> to(row),old=index;
            for (auto& g:groups) for (auto& wv:g.waves) { uint32_t next=0; for (unsigned k=0;k<5;k++) for (auto& j:wv.job[k]) { for (uint32_t i=0;i<(16u>>k);i++) { to[wv.ys_off+j[1]+i]=wv.ys_off+next+i; index[wv.ys_off+next+i]=old[wv.ys_off+j[1]+i]; } j[1]=next; next+=16u>>k; } if (next!=wv.rows) { if (shared_own_done) (void)c.wait_only(b); return false; } }
            for (size_t i=0;i<red.size();i++) if (i/6>=from) red[i].row=to[red[i].row];
        }
        const unsigned shared=(n+15)/16;
        ram::Batch hold''')
h=t
f='stg/tools/iq_tile_prefill.cpp';t=open(f).read()
t=one(t,'dot8<=63u;','dot8<=255u;')
t=one(t,'ok=e.adopt_preloaded(std::move(image),nullptr,&err) && step.open(','for (const auto& q:ced) step.card.at.pack|=(q.dot8&63u?1u:0u)|(q.dot8&192u?2u:0u); ok=e.adopt_preloaded(std::move(image),nullptr,&err) && step.open(')
u=t
f='stg/tests/test_iq_tile_bounds.cpp';t=open(f).read()
t=one(t,'t.card.dot8=mode==14?21u:mode>11?63u:0u;','t.card.dot8=mode==14?85u:mode>11?255u:0u;')
t=one(t,'std::string err; if (!t.open(b,s,"x",cap,&err))','std::string err; t.card.at.pack=3; if (!t.open(b,s,"x",cap,&err))')
t=one(t,'TileLayout at; if (!at.set(cap)) return 1;','TileLayout at; at.pack=3; if (!at.set(cap)) return 1;')
t=one(t,'if (kn.name.size()>4 && !kn.name.compare(kn.name.size()-4,4,"_mix"))','if (kn.name.size()>4 && (!kn.name.compare(kn.name.size()-4,4,"_mix") || !kn.name.compare(kn.name.size()-3,3,"_d8")))')
t=one(t,'const bool mix=n.find("_mix")!=std::string::npos;','const bool d8=n.find("_d8")!=std::string::npos,mix=d8 || n.find("_mix")!=std::string::npos;')
t=one(t,'if (!g) R(x+j.first*xs,(K-1)*xs+j.cols*4ull);','if (d8) { if (j.first%16+K>16) { why="job across two blocks"; return false; } if (!g) R(x+TileLayout::packed(j.first/16*16,j.cols),TileLayout::packed(16,j.cols)); } else if (!g) R(x+j.first*xs,(K-1)*xs+j.cols*4ull);')
open(f,'w').write(t);open('stg/core/ds41_iq1m_tile.hpp','w').write(h);open('stg/tools/iq_tile_prefill.cpp','w').write(u)
