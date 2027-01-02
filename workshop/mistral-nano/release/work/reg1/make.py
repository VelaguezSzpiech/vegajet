exec(open('../facts/prep.py').read())
s=s.replace('constexpr uint32_t kDraftLanes = 4;', 'constexpr uint32_t kDraftLanes = 10; static bool reg_on=false;').replace('split[4][3], pure5;', 'split[4][3], pure5, direct[31], ep;')
s=s.replace('        s.pure5 = K(','''        for(unsigned m=8;m<=30;m++)s.direct[m]=K(("reg"+std::to_string(m)).c_str(),"direct");
        s.ep=K("reg8","ep");
        s.pure5 = K(''')
s=s.replace('        // Only the measured single-product',Path('patch').read_text()+'        // Only the measured single-product')
s=s.replace('static bool force_width','static size_t draft_batch=4;static bool force_width')
Path('wide.hpp').write_text(h.replace('start += 4','start += ::draft_batch').replace('start + 4','start + ::draft_batch'))
s=s.replace('for(int kind:{0,1,2,3})','for(int kind:{0,1,2,3,4,5,6,7,8,9,10,11,12,13})')
s=s.replace('force_width=kind>=2;pm=kind==3;', '''reg_on=kind>=2&&kind!=13;
                    draft_batch=kind>=4&&kind!=13?10:4;
                    force_width=kind==5||kind==7||kind==9||kind==10||kind==12;
                    pm=kind>=8&&kind<=10;''')
s=s.replace('32,kind?1:0','32,(kind==0||kind==2||kind==8||kind==13)?0:(kind==6||kind==7||kind==10)?2:1')
s=s.replace('                mode="pi";', '''                reg_on=true;draft_batch=10;
                std::ifstream recall("../packed/one/recall.bin",std::ios::binary);
                for(auto& q:test){
                    uint32_t n=0;if(!recall.read(reinterpret_cast<char*>(&n),4)||n<1||n>64)die("bad tail");
                    q.ids.resize(Engine::boundary+n);
                    if(!recall.read(reinterpret_cast<char*>(q.ids.data()+Engine::boundary),4*n))die("tail");
                    q.max_new=844;
                }
                fprintf(stderr,"row probe depth 99\\n");
                serve_lanes(e,test,lanes,eos_list,32,1,false,false,stderr);
                return 0;''')
assert 's.direct[m]=K' in s
Path('facts.cpp').write_text(s)
