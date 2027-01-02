from pathlib import Path
s=Path('../../src/tools/m5n/vj_m5n_engine.cpp').read_text().replace('vm::FastSeg snap{};', 'std::map<std::string,vm::GemvSetFastKA> captures;')
i=s.index('        if(abl==11 && !cap_rows')
j=s.index('#endif',i)
s=s[:i]+'''        if(abl==11 && &s==&r[0] && t.a.nseg){
            auto a=t.a;
            std::string id;
            for(unsigned i=0;i<a.nseg;i++)id+="_"+std::to_string(a.seg[i].rows)+"x"+std::to_string(a.seg[i].cols);
            if(!captures.count(id)){
                auto save=[&](auto& p,unsigned bytes){
                    if(!p)return;
                    auto dst=s.q.alloc(bytes);
                    s.q.dispatch(s.k.state_copy,vm::StateCopyKA{uint64_t(dst),uint64_t(p),bytes,0},true,(bytes+4095)/4096);
                    p=(std::remove_reference_t<decltype(p)>)dst;
                };
                for(unsigned i=0;i<a.nseg;i++){
                    auto& g=a.seg[i];
                    unsigned n=a.m*g.cols;
                    save(g.xq,g.flags&4?n*4:g.xd?n:n+n/8);
                    save(g.xd,n/8);
                }
                if(a.gate_wgs)save(a.gdp.x,a.m*a.gdp.x_stride*4);
                if(a.router_wgs)save(a.router.x,a.m*vm::kMixDim*4);
                captures[id]=a;
            }
        }
'''+s[j:]
i=s.index('        if(abl==11 && cap_rows)')
j=s.index('#endif',i)
s=s[:i]+'''        if(abl==11)for(auto& [id,a]:captures){
            std::ofstream out("group"+id+".bin",std::ios::binary);
            auto put=[&](uint32_t u){out.write((char*)&u,4);};
            auto dump=[&](auto p,size_t bytes){
                std::vector<char> v(bytes);sys.from_device(v.data(),(const void*)p,bytes);out.write(v.data(),bytes);
            };
            put(a.m);put(a.rg);put(a.nseg);put(a.router_wgs);put(a.gate_wgs);
            for(unsigned i=0;i<a.nseg;i++){
                auto& g=a.seg[i];unsigned n=a.m*g.cols,w=g.rows*g.cols;
                put(g.rows);put(g.cols);put(g.flags);put(!!g.xd);put(g.y_stride);put(g.y_q_cols);
                dump(g.xq,g.flags&4?n*4:g.xd?n:n+n/8);
                if(g.xd)dump(g.xd,n/8);
                if(g.flags&4)dump(g.o_norm,g.cols*4);
                dump(g.wq,w);dump(g.wd,w/16);
            }
            if(a.router_wgs){put(a.router.rows);dump(a.router.x,a.m*vm::kMixDim*4);dump(a.router.w,a.router.rows*vm::kMixDim*2);}
            if(a.gate_wgs){
                auto& g=a.gdp;put(g.nh);put(g.dim);put(g.x_stride);
                unsigned n=g.nh*g.dim;
                dump(g.x,a.m*g.x_stride*4);dump(g.w_decay,n);dump(g.w_decay_d,n/16);
                dump(g.w_beta,3*n);dump(g.w_beta_d,3*n/16);dump(g.dt_bias,g.nh*4);dump(g.neg_exp_a,g.nh*4);
            }
            if(!out)die("snapshot write");
        }
'''+s[j:]
i=s.index('                    for(int w:',s.index('if(mode=="shapes")'))
j=s.index('                    fprintf(stderr,"shape pause',i)
s=s[:i]+'''                    for(int w:{8,10,20,30}){
                        arm("base",w,32,false,0);
                        arm("baseMRI",w,32,false,7);
                    }
                    arm("capture",30,1,false,11);
'''+s[j:]
Path('capture.cpp').write_text(s.replace('mode=="finish"?96:64','96'))
