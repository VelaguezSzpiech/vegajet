from pathlib import Path
src=Path('harness.inc').read_text()
i=src.index('    Kernel up[2]')
j=src.index('    auto send=',i)
src=src[:i]+'''    Kernel up[2][3];
    for(int k=0;k<2;k++){
        auto t=std::to_string(k?8:4);
        std::string base="../../n32bank/long20_vj_m5n_";
        up[k][0]=q.load(base+"up"+t+".co","vj_m5n_compact_up",mods);
        up[k][1]=q.load("reuse"+t+"x2.co","vj_m5n_compact_up",mods);
        up[k][2]=q.load("reuse"+t+"x4.co","vj_m5n_compact_up",mods);
    }
'''+src[j:]
i=src.index('    auto part=floats')
j=src.index('    for(auto& sample:samples)',i)
src=src[:i]+'''    mk::UpArgs u{(uint8_t*)send(bank[0]),stride,items,num,z,zs,h,sc,hs};
    unsigned index=0;
'''+src[j:]
src=src.replace('        a.m=m;a.items=10*m;ar.count=m*3072;','')
i=src.index('        q.dispatch(up')
j=src.index('        auto base=capture(0);',i)
src=src[:i]+'''        auto run=[&](unsigned side){
            if(heat.hot())die("heat guard");
            const unsigned group=64u<<side;
            q.dispatch(up[k][side],u,true,m*10*((hs+group-1)/group));
            auto t=std::chrono::steady_clock::now();q.submit();q.wait();
            return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
        };
        auto capture=[&](unsigned side){
            auto poison=side?0xc0ffeeff:0xdeadbeef;
            check(hsa_amd_memory_fill(h,poison,cap*hs/4),"h fill");
            check(hsa_amd_memory_fill(sc,poison,cap*hs/32),"sc fill");
            run(side);
            std::vector<unsigned char> bytes;
            auto got=[&](const void*p,size_t n){size_t off=bytes.size();bytes.resize(off+n);sys.from_device(bytes.data()+off,p,n);};
            got(h,m*10*hs);got(sc,m*10*hs/8);
            return bytes;
        };
        for(unsigned test:{1,2}) {
'''+src[j:]
src=src.replace('capture(1)','capture(test)').replace('run(arm)','run(arm?test:0)').replace('printf("PASS %u M%u','printf("PASS x%u %u M%u').replace('",index++,m,count','",1u<<test,index++,m,count').replace('    printf("heat pause_ms','    }\n    printf("heat pause_ms')
Path('upbench.inc').write_text(src)
Path('upbuild').write_text(Path('build').read_text().replace('probe','upbench').replace('harness.inc','upbench.inc'))
Path('upwatch.py').write_text(Path('watch.py').read_text().replace('./probe','./upbench'))
Path('upjob.sh').write_text(Path('run.sh').read_text().replace('watch.py','upwatch.py'))
