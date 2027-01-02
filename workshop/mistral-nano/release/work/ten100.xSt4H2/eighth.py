exec(open('seventh.py').read())
for k,p in [('spx0','sply1'),('head8','front1')]:
 a=Path('ship/long20_'+k+'.co')
 if not a.exists():a.symlink_to('../'+p+'/v000.hsaco')
sub('struct Rank {',Path('preamble').read_text()+'''static unsigned headmode=0;
struct Rank {
    vjhsa::Kernel front,pair;''')
sub('        for (auto v:{1,2,3,14,15,18,19}){','''        s.front=K("head8","batch_front"); s.pair=K("head8","batch_pick");
        for (auto v:{0,1,2,3,14,15,18,19}){''')
sub('            s.tmp=f(s,30u*8*7168);','            s.tmp=f(s,30u*4*87392);')
# All full vocabulary calls use the K-major layout if draft scoring is separate.
sub('            s.out = mat(s, L.q8("output.weight"));','''            auto vocab=L.q8("output.weight");
            if(!draft_map.empty()){
                const unsigned N=vocab.rows,K=vocab.cols;
                if(N>87392 || N%8 || K!=D)die("head shards");
                auto tmp=vocab;
                for(unsigned t=0;t<N;t+=32){
                    for(unsigned j=0;j<K/16;j++)for(unsigned n=t;n<std::min(N,t+32);n++)
                        memcpy(tmp.q.data()+16*(j*N+n),vocab.q.data()+16*(n*(K/16)+j),16);
                    for(unsigned j=0;j<K/32;j++)for(unsigned n=t;n<std::min(N,t+32);n++)
                        tmp.d[j*N+n]=vocab.d[n*(K/32)+j];
                }
                s.out=mat(s,tmp);
            }else s.out=mat(s,vocab);''')
sub('            if (fast) {\n                FastSet t(rows, 2);', '''            if(!draft&&!draft_map.empty()){
                if(!fast)s.q.dispatch(s.k.quant,mk::QuantArgs{x,s.fxq,s.fxd,D,0,0},true,D/64,rows,1,64);
                const unsigned v=rows<=4?0:2, split=1u<<v;
                FastSet t(rows,2);
                auto& seg=t.add(w,fast?(const void*)xq[&s-r]:s.fxq,fast?nullptr:s.fxd,s.logits,w.rows);
                seg.wg_end=(((w.rows+63)/64)*((rows+3)/4)*split+3)/4;
                seg.y_q_cols=(w.rows+255)/256;
                seg.y_xd=s.tmp;
                s.q.dispatch(s.sp[1][v],t.a,true,seg.wg_end);
                if(split>1)s.q.dispatch(s.red[1][v],t.a,true,seg.y_q_cols,rows);
            }else if (fast) {
                FastSet t(rows, 2);''')
spec=Path('staged/tools/m5n/m5n_spec_engine.inc').read_text()
i=spec.index('            for (uint32_t t = 0;',spec.index('    void lane_front'))
spec=spec[:i]+'''            if((headmode&1) && M<=20){
                MultiIn a{s.embd.q,s.embd.d,s.enorm,s.hnorm,s.mtp_in,{},{}};
                for(unsigned t=0;t<M;++t)a.tok[t]=toks[t],a.hist[t]=before[t][k];
                s.q.dispatch(s.front,a,true,M,1,1,1024);
            }else
'''+spec[i:]
i=spec.index('            write_mix(s, true, nullptr',spec.index('        uint32_t base = 0;',spec.index('    std::vector<Draft> draft_lanes')))
j=spec.index('            for (uint32_t t',i)
k=spec.index('            for (uint32_t t',spec.index('s.k.draft_rerank',j))
spec=spec[:i]+spec[spec.index('            const auto cand',i):j]+'''            const auto& w=screen_head(s);
            if((headmode&2)&&n>=8&&w.rows<=24576&&w.rows%8==0){
                auto norm=mix_args(s,nullptr,nullptr,nullptr,{read_of(Gates{{1.0f,0.0f,0.0f}},s.shared_norm,s.h)});
                norm.read[0].q=s.hq;
                s.q.dispatch(s.k.write_mix_fast,norm,true,n,1,1,1024);
                FastSet t(n,2);
                t.add(w,s.hq,nullptr,s.logits,w.rows).wg_end=w.rows/8;
                s.q.dispatch(s.direct[n],t.a,true,w.rows/8,1,1,512);
                s.q.dispatch(s.pair,MultiPick{s.logits,s.cand,s.cand_lg,w.rows},true,96,n,1,64);
            }else{
                write_mix(s,true,nullptr,nullptr,nullptr,{read_of(Gates{{1.0f,0.0f,0.0f}},s.shared_norm,s.h)});
'''+spec[j:k]+'''            }
'''+spec[k:]
Path('meight.inc').write_text(spec)
sub('#include "tools/m5n/m5n_spec_engine.inc"','#include "meight.inc"')
i=s.index('                teacher(1,"ff10")')
j=s.index('                    for(auto& r:e.r)r.q.set_profile(pm);',i)
s=s[:i]+'''                teacher(1,"hd10");teacher(2,"hd20");teacher(3,"hd30");
                for(int n:{10,8})for(int kind=0;kind<24;kind++){
                    if(n==8&&!(kind==0||kind==1||kind==3||kind==7||kind==10||kind==11||kind==13||kind==14||kind==17))continue;
                    e.flush();
                    force_width=kind==1||kind==2||kind==3||kind==4||kind==5||kind==6||kind==7;
                    int depth=kind==0||kind==1?0:kind==2||kind==3||kind==4||kind==8||kind==10||kind==12?1:kind>=21?3:2;
                    dwindow=kind==18?0:kind==19?128:kind==20?512:256;
                    headmode=kind==2||kind==5||kind==8||kind==9?0:kind==3||kind==6||kind==10||kind==11||kind==14||kind==16||kind==21?1:3;
                    price=kind==14||kind==15||kind==17||kind==22;
                    confidence=kind==16||kind==17||kind==21?.72:kind==23?.85:0;
                    pm=kind==1||kind==3||kind==7;measure_round=true;
'''+s[j:]
sub('suffix %d\\n",n,kind','head %d\\n",n,kind')
sub('int(confidence*100),nano_suffix','int(confidence*100),headmode')
sub('                auto prose=test;','                headmode=1;\n                auto prose=test;')
Path('eighth.cpp').write_text(s)
