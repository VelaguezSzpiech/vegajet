exec(open('realtest.py').read())
def sub(a,b):
 global s
 assert s.count(a)==1,(s.count(a),a)
 s=s.replace(a,b)
sub('struct Rank {','''static unsigned spmode=0,dwindow=0;
struct Rank {
    vjhsa::Kernel sp[3][24],red[3][24];
    std::map<const int8_t*,Mat> swizzled;
    uint8_t* trans;
    size_t bytes=0;
    float* tmp;''')
sub('            s.q.create(sys, uint32_t(devs[k]));','''            s.q.create(sys, uint32_t(devs[k]));
            s.trans=(uint8_t*)s.q.alloc(768ull<<20);
            s.tmp=f(s,30u*8*7168);
''')
sub('        s.pick = K("vj_m5n_plan8", "vj_m5n_pick");','''        s.pick = K("vj_m5n_plan8", "vj_m5n_pick");
        for (auto v:{2,3,4,6,7,10}){
            std::string mod="spk"+std::to_string(v);
            s.sp[0][v]=K(mod.c_str(),"tile2d");s.red[0][v]=K(mod.c_str(),"collapse");
        }
        for (auto v:{1,2,3,14,15,18,19}){
            std::string mod="spx"+std::to_string(v);
            s.sp[1][v]=K(mod.c_str(),"tile2d");s.red[1][v]=K(mod.c_str(),"collapse");
        }''')
for typ,loc,vs in [('spk','spl2',[2,3,4,6,7,10]),('spx','sply1',[1,2,3,14,15,18,19])]:
 for v in vs:
    p=Path(f'ship/long20_{typ}{v}.co')
    if not p.exists():p.symlink_to(f'../{loc}/v{v:03}.hsaco')
sub('        auto Q = [&](const std::string& n) { return mat(s, L.q8(p + n)); };','''        auto trans=[&](const Mat& id,const Loader::Q8& src){
            size_t bytes=src.q.size()+src.d.size()*2;
            if(s.bytes+bytes>(768ull<<20))die("layout too big");
            const auto K=src.cols,N=src.rows;
            if(N%8||K%32||K>4096)die("q8 shape");
            std::vector<uint8_t> v(bytes);
            for(unsigned t=0;t<N;t+=32){
                for(unsigned j=0;j<K/16;j++)for(unsigned n=t;n<std::min(N,t+32);n++)
                    memcpy(v.data()+16*(j*N+n),src.q.data()+16*(n*(K/16)+j),16);
                for(unsigned j=0;j<K/32;j++)for(unsigned n=t;n<std::min(N,t+32);n++)
                    memcpy(v.data()+src.q.size()+2*(j*N+n),src.d.data()+2*0+n*(K/32)+j,2);
            }
            auto q=s.trans+s.bytes;
            sys.to_device(q,v.data(),bytes);
            s.swizzled[id.q]={(int8_t*)q,(uint16_t*)(q+src.q.size()),N,K};
            s.bytes+=(bytes+255)&~255ull;
        };
        bool proj=vm::kMtpBlock!=i && vm::kMixers[i]=='G' && (vm::kFfns[i]!='E'||i<15);
        auto Q = [&](const std::string& n) {
            auto weights=L.q8(p+n);auto a=mat(s,weights);
            if(n=="ffn_up.weight"||n=="ffn_up_shexp.weight"||n=="ffn_down.weight"||
               (proj&&n=="ffn_latent_down.weight"))trans(a,weights);
            return a;
        };''')
sub('            b.og = row_slice(b.qkvo, mq.rows + mk_.rows + mv_.rows, mog.rows);','''            b.og = row_slice(b.qkvo, mq.rows + mk_.rows + mv_.rows, mog.rows);
            if(proj){trans(b.q,mq);trans(b.k,mk_);trans(b.v,mv_);trans(b.og,mog);}''')
sub('            b.down_lat = mat(s, m);','            b.down_lat = mat(s, m);trans(b.down_lat,m);')
sub('        b.down = mat(s, down);','')
sub('        b.lat_up = mat(s, lat);','        if(mtp)fprintf(stderr,"packed %.1f MiB\\n",s.bytes/1048576.0);')
sub('                if (moe) gemv(s, true, s.latn,','                if (moe) die("need merged");\n                if (moe) gemv(s, true, s.latn,')
sub('        // Pair adjacent M tiles for each block of eight outputs.', '''        if(lane_step && spmode && t.a.m>=9 && t.a.rg>=2) {
            auto a=t.a;
            const auto& g=a.seg[0];
            bool open=a.gate_wgs>0,up=g.flags==(vm::kSegCrelu2|vm::kSegQ8Out),down=!g.flags&&g.xd&&g.rows==3072;
            unsigned m=a.m;
            bool hits=(spmode&1 && open)||(spmode&2&&down)||(spmode&4&&up&&(m>=18||g.rows==4096));
            if(hits&&s.swizzled.count(g.wq)){
                bool large=g.rows==4096||g.cols==4096;
                unsigned v=open?(m<=19?6:m<=23?4:m<=24?10:2):
                    down?(large?(m>=26?19:18):(m%4==0||m>24?14:15)):
                    large?(m==20?3:1):m>=24||m==18?2:3;
                unsigned b=!open,h=4+(open?v/4:v%12/4),splits=open?(v&2?8:4):1u<<(v&3);
                if(a.gate_wgs)a.gate_wgs=a.gdp.nh*((m+3)/4);
                a.router_wgs*=(m+7)/8;
                unsigned end=a.gate_wgs+a.router_wgs,endr=0,space=0;
                for(unsigned j=0;j<a.nseg;j++){
                    auto& seg=a.seg[j];
                    auto& W=s.swizzled.at(seg.wq);
                    if(W.rows!=seg.rows||W.cols!=seg.cols)die("q8 metadata");
                    seg.wq=W.q;seg.wd=W.d;
                    seg.y_xd=s.tmp+space;
                    space+=seg.rows*m*splits;
                    seg.y_q_cols=(endr+=(seg.rows+255)/256);
                    seg.wg_end=(end+=((seg.rows+63)/64*((m+h-1)/h)*splits+3)/4);
                }
                if(space>30*8*7168)die("partial buffer");
                s.q.dispatch(s.sp[b][v],a,!(up&&g.rows!=4096),end);
                s.q.dispatch(s.red[b][v],a,true,endr,m);
                if(up)s.q.dispatch(s.ep,t.a,true,(g.rows+255)/256,m);
                return;
            }
        }
        // Pair adjacent M tiles for each block of eight outputs.''')
i=s.index('        const bool select = !gdp && n > topk;',s.index('void mixer_and_routed_fast'))
s=s[:i]+'''        uint32_t trim=0;
        if(lane_step&&dwindow&&&b==&s.mtp&&n>dwindow){
            uint32_t lo=n;
            for(unsigned t=0;t<M;++t)lo=std::min(lo,lane_rows.row[t]&vm::kPositionMask);
            if(n-lo<=dwindow)trim=n-dwindow;
            n-=trim;
        }
'''+s[i:]
sub('            s.q.dispatch(s.k.attn_chunk_lanes, vm::AttnChunkLanesKA{{s.qrow, b.kv, chosen, s.apart, s.astat, uint32_t(paired), nh, nchunk, topk}, lane_rows','''            auto hist=lane_rows;
            if(trim)for(unsigned j=0;j<M;j++)hist.row[j]-=trim;
            s.q.dispatch(s.k.attn_chunk_lanes, vm::AttnChunkLanesKA{{s.qrow, b.kv+size_t(trim)*mk::kKvRow, chosen, s.apart, s.astat, uint32_t(paired), nh, nchunk, topk}, hist''')
sub('s.fxq, s.fxd}, lane_rows}, true, nh, M);','s.fxq, s.fxd}, hist}, true, nh, M);')
h=Path('wide.hpp').read_text()
h=h.replace('static bool force_width','static bool force_width') 
h=h.replace('if(::force_width){','if(::force_width){').replace('        return p;\n    }\n#ifdef M5N_SUFFIX','        if(p.rows<=m)return p;\n    }\n#ifdef M5N_SUFFIX')
h=h.replace('(d && c.reach[d] <= gate.row_cost())','(d && !force_width && c.reach[d] <= (confidence>0?confidence:gate.row_cost()))')
h=h.replace('(d && !gate.worth_drafting','(d && !force_width && confidence==0 && !gate.worth_drafting')
h=h.replace('    void observe(size_t n, double t) {','    void observe(size_t n, double t) {')
h=h.replace('    wide::Curve curve;','''    wide::Curve curve;
    if(price)for(unsigned x=9;x<31;++x)curve.ms[x]-=x<17?1.35:x<24?2.45:3.35;''')
Path('wide7.hpp').write_text(h)
sub('#include "wide.hpp"','static double confidence=0;static int price=0;\n#include "wide7.hpp"')
i=s.index('                teacher(1,"real10")')
j=s.index('                auto prose=test;',i)
s=s[:i]+'''                spmode=7;
                teacher(1,"ff10");teacher(2,"ff20");teacher(3,"ff30");
                for(int n:{10,8})for(int kind=0;kind<34;kind++){
                    if(n==8&&!(kind==0||kind==2||kind==6||kind==13||kind==16||kind==19||kind==25))continue;
                    e.flush();
                    spmode=kind==1||kind==4||kind==9?0:kind==7?1:kind==8?6:7;
                    force_width=kind>=3&&kind<=10||kind==14||kind==17||kind==20||kind==23||kind==24;
                    int depth=kind<=1?0:kind==2||kind==3||kind==4||kind==10||kind==12||kind==15||kind==18||
                                  kind==21||kind==25||kind==32?1:kind>=28&&kind<=30?3:2;
                    dwindow=kind<12?0:kind<15?128:kind<18?512:kind<21?1024:kind==23?0:256;
                    price=kind==6||kind==11||kind==25||kind==26||kind==27||kind==29||kind>=31;
                    confidence=kind==26||kind==28||kind==31?.72:kind==27||kind==29?.9:0;
                    nano_suffix=kind==30||kind==31||kind==32||kind==33;
                    pm=kind==10||kind==24;measure_round=true;
                    for(auto& r:e.r)r.q.set_profile(pm);
                    fprintf(stderr,"CASE %d %d\\nMETA sp %d window %d forced %d k %d price %d conf %d suffix %d\\n",n,kind,spmode,dwindow,force_width,depth,price,int(confidence*100),nano_suffix);
                    std::deque<Req> group(test.begin(),test.begin()+n);
                    for(auto& q:group)q.max_new=64;
                    serve_lanes(e,group,lanes,eos_list,32,depth,false,false,stderr);
                    e.flush();
                    for(auto& r:e.r)r.q.set_profile(false);
                    force_width=pm=measure_round=false;
                }
                spmode=7;dwindow=256;confidence=price=0;nano_suffix=false;
'''+s[j:]
i=s.index('                test=prose;')
j=s.index('                return 0;',i)
s=s[:i]+s[j:]
assert 'confidence>0' in h
Path('seventh.cpp').write_text(s)
