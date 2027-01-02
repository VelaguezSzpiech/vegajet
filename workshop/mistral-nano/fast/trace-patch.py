from pathlib import Path
p=Path("tools/m5n/m5n_hsa.hpp")
s=p.read_text()
s=s.replace("    int mri_layer=-2;","""    int mri_layer=-2;
    std::map<std::string,uint64_t> mri_count,mri_bytes;
    std::map<std::string,std::string> mri_names;
    std::vector<std::vector<uint64_t>> mri_args;
    std::map<uint64_t,std::pair<std::string,uint64_t>> mri_matrices;
    // Charge a matrix once per step, on its first appearance in the
    // arguments of a barrier group. Expert byte counts use distinct IDs.
    void charge_mri(const std::vector<unsigned>& distinct) {
        if(labels.size()!=mri_args.size())die("unaligned MRI record");
        for(size_t j=0;j<labels.size();++j) {
            const auto& key=labels[j];
            ++mri_count[key];
            for(uint64_t a:mri_args[j]){
                auto w=mri_matrices.find(a);
                if(w==mri_matrices.end())continue;
                const auto& [name,n]=w->second;
                uint64_t mult=1;
                if(name=="expert_up" || name=="expert_down"){
                    int layer=std::stoi(key);
                    if(layer<0 || !distinct.at(layer))die("missing MoE IDs");
                    mult=distinct.at(layer);
                }
                mri_bytes[key]+=mult*n;
                if(mri_names[key].find("+"+name+"+")==std::string::npos)
                    mri_names[key]+="+"+name+"+";
                mri_matrices.erase(w);
            }
        }
        mri_args.clear();
        mri_matrices.clear();
    }""")
s=s.replace('        std::memcpy(dst, ka, size);','''#ifdef M5N_TAGS
        if(tag && &k!=&stamp) {
            if(mri_args.size()<labels.size())mri_args.emplace_back();
            auto& args64=mri_args.back();
            const auto n=args64.size();
            args64.resize(n+sizeof(A)/8);
            if(sizeof(A)>=8)std::memcpy(args64.data()+n,ka,sizeof(A)/8*8);
        }
#endif
        std::memcpy(dst, ka, size);''')
p.write_text(s)
p=Path("tools/m5n/vj_m5n_engine.cpp")
s=p.read_text()
s=s.replace("struct Rank {","""struct Rank {
#ifdef M5N_TAGS
    int32_t* pickbase=nullptr;
    int32_t* saved_ids=nullptr;
#endif""")
s=s.replace("            s.ids = static_cast<int32_t*>(s.q.alloc(C * 40));","""            s.ids = static_cast<int32_t*>(s.q.alloc(C * 40));
#ifdef M5N_TAGS
            s.saved_ids=s.ids;
            s.pickbase=static_cast<int32_t*>(s.q.alloc(vm::kBlocks*kMaxChunk*40));
#endif""")
s=s.replace('        for(auto& s:r)s.q.mri_layer=index;', '''        for(auto& s:r){
            s.q.mri_layer=index;
            if(index>=0 && s.q.tag)s.ids=s.pickbase+size_t(index)*kMaxChunk*10;
        }''')
s=s.replace("        if(abl==7)for(auto& s:r)s.q.read_tags();","""        if(abl==7)for(auto& s:r) {
            auto& q=s.q;
            std::vector<int32_t> ids(nblocks*kMaxChunk*10);
            s.ids=s.saved_ids;
            sys.from_device(ids.data(),s.pickbase,ids.size()*4);
            auto add=[&](const std::string& n,const void* ptr,uint64_t bytes){
                if(ptr && bytes)q.mri_matrices.emplace(uint64_t(ptr),std::pair{n,bytes});
            };
            auto mat=[&](const std::string& n,const Mat& a){
                add(n,a.q,uint64_t(a.rows)*a.cols*34/32);
            };
            std::vector<unsigned> distinct(nblocks);
            mat("vocab",s.out);
            for(unsigned i=0;i<nblocks;++i){
                auto& b=s.blocks[i];
                mat("qkvo",b.qkvo);
                mat("qkvik",b.qkvik);
                mat("o",b.o);
                mat("idx_q",b.idx_q);
                mat("up",b.up);
                mat("down",b.down);
                mat("down_lat",b.down_lat);
                mat("lat_down",b.lat_down);
                add("gate",b.gate,uint64_t(vm::kExpertCount)*D*(b.gate_bf16?2:4));
                if(b.ffn!='E')continue;
                add("expert_up",b.w1,b.stride);
                add("expert_down",b.w2,b.stride);
                std::array<bool,vm::kExpertCount> seen{};
                for(unsigned j=0;j<rows.size()*10;++j){
                    auto id=unsigned(ids[i*kMaxChunk*10+j]);
                    if(id>=seen.size())die("MRI expert ID out of range");
                    if(!seen[id])++distinct[i],seen[id]=true;
                }
                if(distinct[i]<10)die("missing MRI expert IDs");
            }
            q.charge_mri(distinct);
            q.read_tags();
        }""")
p.write_text(s)
p=Path("tools/m5n/m5n_fast_bench.inc")
s=p.read_text().replace('''                fprintf(stderr,"TAG_MRI %u %u %s %.7f %llu\\n",m,q.dev,key.c_str(),
                    vegajet::ds41tagmri::ticks_to_ms(v)/n,(unsigned long long)q.weights/n);
            q.totals.clear();''','''                fprintf(stderr,"TAG_MRI %u %u %s %.7f %llu %.3f %s\\n",m,q.dev,key.c_str(),
                    vegajet::ds41tagmri::ticks_to_ms(v)/n,(unsigned long long)q.mri_bytes[key]/n,
                    double(q.mri_count[key])/n,q.mri_names[key].empty()?"-":q.mri_names[key].c_str());
            q.mri_count.clear();q.mri_bytes.clear();q.mri_names.clear();
            q.totals.clear();''')
assert 'mri_count' in s
p.write_text(s)
p=Path('tools/m5n/fast_report.py')
s=p.read_text().replace('_,m,dev,label,ms,weights=line.split()', '_,m,dev,label,ms,weights,count,names=line.split()').replace('ms=float(ms),weights=int(weights)))','ms=float(ms),weights=int(weights),count=float(count),names=names))')
p.write_text(s)
