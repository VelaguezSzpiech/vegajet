exec(open('build1.py').read())
s=s.replace('static int thin_mode=0;', '''static int thin_mode=0;
static int32_t *profiles=nullptr;
static int record_routes=0;
static constexpr int route_pitch=320;
static float* example_logit=nullptr;
static int8_t* example_zq=nullptr;
static float* example_zs=nullptr;''')
s=s.replace('            s.ids = static_cast<int32_t*>', '''            if(!profiles) {
                profiles=static_cast<int32_t*>(s.q.alloc(vm::kBlocks*route_pitch*4));
                example_logit=f(s,32*512);
                example_zq=static_cast<int8_t*>(s.q.alloc(32*768));
                example_zs=f(s,32*24);
            }
            s.ids = static_cast<int32_t*>''')
s=s.replace('        for (auto& s : r) mixer_and_routed(s, blk(s));', '''        for (auto& s : r) {
            if(&s==&r[0]&&moe&&lane_step&&index>=0&&record_routes) {
                if(M>30||index>=40)die("capture overflow");
                auto ids=s.ids; auto lg=s.lg; auto zq=s.zq; auto zs=s.zs;
                s.ids=profiles+route_pitch*index;
                if(index==10) {s.lg=example_logit;s.zq=example_zq;s.zs=example_zs;}
                mixer_and_routed(s,blk(s));
                s.ids=ids;s.lg=lg;s.zq=zq;s.zs=zs;
            }else mixer_and_routed(s, blk(s));
        }''')
s=s.replace("            path('V',rows.size(),ms_since(t));",'''            if(record_routes && rows.size()>=10) {
                static std::ofstream trace("route.bin",std::ios::binary);
                uint32_t m=rows.size();
                trace.write((char*)&m,4);
                auto append=[&](void* p,size_t bytes) {
                    std::vector<uint8_t> v(bytes);
                    e.sys.from_device(v.data(),p,bytes);
                    trace.write((char*)v.data(),bytes);
                };
                append(profiles,vm::kBlocks*route_pitch*4);
                append(example_logit,m*512*4);
                append(example_zq,m*768);
                append(example_zs,m*24*4);
                if(!trace)die("route capture");
            }
            path('V',rows.size(),ms_since(t));''')
s=s.replace('9,10,11}){','9,10,11,12,13,14}){').replace('                    e.flush();\n                    if(n==8', '                    e.flush();\n                    record_routes=kind>=12;\n                    if(n==8').replace('                    force_width=kind==3', '''                    if(record_routes)thin_mode=0;
                    force_width=kind==13||kind==14||kind==3''').replace('(kind==0||kind==11)?0:(kind==6)?2:1','(kind==0||kind==11||kind==12)?0:(kind==6||kind==14)?2:1')
s=s.replace('                thin_mode=1;\n','                record_routes=0;\n                thin_mode=1;\n')
assert 'record_routes=kind>=12' in s and 'route.bin' in s and 'capture overflow' in s
Path('facts.cpp').write_text(s)
