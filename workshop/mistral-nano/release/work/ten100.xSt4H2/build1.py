exec(open('../facts/prep.py').read())
s=s.replace('struct Block {', 'static int thin_mode=0;\nstruct Block {\n    Mat thin[5];')
s=s.replace('    vjhsa::Kernel split[4][3], pure5,','    vjhsa::Kernel tile[6], split[4][3], pure5,')
s=s.replace('        s.ep = K(','''        for(unsigned j:{0,1,4,5})s.tile[j]=K(("tiny"+std::to_string(j)).c_str(),"tile2d");
        s.ep = K(''')
s=s.replace('        auto F = [&](const std::string& n) {', '''        auto transposed=[&](const Loader::Q8& src){
            if (src.cols!=3072||src.rows%64)die("bad layout");
            Loader::Q8 dst=src;
            for(unsigned n=0;n<src.rows;n+=32){
                for(unsigned u=0;u<192;u++)for(unsigned j=n;j<n+32;j++)
                    std::memcpy(&dst.q[(u*src.rows+j)*16],&src.q[(j*192+u)*16],16);
                for(unsigned u=0;u<96;u++)for(unsigned j=n;j<n+32;j++)
                    dst.d[u*src.rows+j]=src.d[j*96+u];
            }
            return mat(s,dst);
        };
        auto F = [&](const std::string& n) {''')
s=s.replace('            b.qkvo = concat_rows', '''            b.thin[0]=transposed(mq);
            b.thin[1]=transposed(mk_);
            b.thin[2]=transposed(mv_);
            b.thin[3]=transposed(mog);
            b.qkvo = concat_rows''')
s=s.replace('        b.lat_down = Q("ffn_latent_down.weight");','''        auto lat_dn=L.q8(p+"ffn_latent_down.weight");
        b.lat_down=mat(s,lat_dn);
        if(b.mixer=='G')b.thin[4]=transposed(lat_dn);''')
s=s.replace('        b.down = mat(s, down);','').replace('        b.lat_up = mat(s, lat);','')
s=s.replace('                if (moe) gemv(s, true, s.latn,','                if (moe) die("no split down in measured build");\n                if (moe) gemv(s, true, s.latn,')
s=s.replace('        launch(s, t0);','''        if(lane_step && gdp && thin_mode && M>=12 && (thin_mode==1||M>16)){
            auto a=t0.a;
            a.gate_wgs=a.gdp.nh*((M+3)/4);
            a.router_wgs*=(M+7)/8;
            unsigned end=a.gate_wgs+a.router_wgs;
            for(unsigned j=0;j<a.nseg;j++){
                auto& seg=a.seg[j];
                if(seg.rows!=b.thin[j].rows||seg.cols!=3072||!b.thin[j].q||seg.xd||seg.flags)die("bad packed GEMM");
                seg.wg_end=(end+=seg.rows/64);
                seg.wq=b.thin[j].q;
                seg.wd=b.thin[j].d;
            }
            unsigned v=(M>=13 && M<=16)?5:(M>=25&&!moe?4:0);
            unsigned block=v==0?12:16;
            s.q.dispatch(s.tile[v],a,true,end,(M+block-1)/block);
        } else launch(s, t0);''',1)
i=s.index('                for(int n:{8,10})for(int kind:')
j=s.index('                mode="pi";',i)
s=s[:i]+'''                for(int n:{10,8})for(int kind:{0,1,2,3,4,5,6,7,8,9,10,11}){
                    e.flush();
                    if(n==8&&kind!=0&&kind!=2&&kind!=4)continue;
                    thin_mode=(kind==0||kind==1||kind==7||kind==10||kind==11)?0:(kind==4||kind==5)?2:1;
                    force_width=kind==3||kind==5||kind==7||kind==8;
                    pm=kind==7||kind==8;measure_round=true;
                    for(auto& r:e.r)r.q.set_profile(pm);
                    fprintf(stderr,"CASE %d %d\\n",n,kind);
                    std::deque<Req> group(test.begin(),test.begin()+n);
                    for(auto& q:group)q.max_new=64;
                    serve_lanes(e,group,lanes,eos_list,32,(kind==0||kind==11)?0:(kind==6)?2:1,false,false,stderr);
                    e.flush();
                    for(auto& r:e.r)r.q.set_profile(false);
                    force_width=pm=measure_round=false;
                }
                thin_mode=1;
                std::ifstream recall("../packed/one/recall.bin",std::ios::binary);
                for(auto& q:test){
                    uint32_t n=0;if(!recall.read(reinterpret_cast<char*>(&n),4)||n<1||n>64)die("bad tail");
                    q.ids.resize(Engine::boundary+n);
                    if(!recall.read(reinterpret_cast<char*>(q.ids.data()+Engine::boundary),4*n))die("tail");
                    q.max_new=844;
                }
                fprintf(stderr,"row probe depth 99\\n");
                serve_lanes(e,test,lanes,eos_list,32,1,false,false,stderr);
                return 0;
''' + s[j+len('                mode="pi";'):]
assert all(s.count(t)==1 for t in ('Mat thin[','auto transposed=','tile[6]', 'packed GEMM','thin_mode=0;', 'b.thin[0]=transposed','b.thin[4]=transposed','no split down'))
Path('facts.cpp').write_text(s)
