from pathlib import Path
src=Path('../expert/harness.inc').read_text()
src=src.replace('base+"down"+t','"../expert/rowdown"+t').replace('q.load("rowdown"+t','q.load("i8down"+t')
a=src.index('    unsigned index=0, seq')
src=src[:a]+'''    auto lkernel=q.load("i8lat.co","vj_m5n_latent_i8",mods);
    auto lcells=(uint64_t*)q.alloc_uncached(2*3*per*8);
    check(hsa_amd_memory_fill(lcells,0,2*3*per*2),"zero latent");
    std::vector<uint32_t> refs(cap);
    std::vector<float> weights(cap);
    for(unsigned i=0;i<cap;++i){refs[i]=i;weights[i]=float(i%10==0);}
    vm::UpLatFastKA la{};
    la.ar.me=0; la.ar.half=1;la.ar.status=status;la.ar.x=floats(30*(3072+768));
    la.red={part,(uint32_t*)send(refs),(float*)send(weights),nullptr,1};
    la.norm={nullptr,(float*)send(gamma),floats(30*256),1,0,1e-5f};
    la.up.y_xq=(int8_t*)q.alloc(30*256);la.up.y_xd=floats(30*8);
    la.up.y_q_cols=la.up.y_stride=256;
    unsigned lepoch=65530;
    auto compare_int8=[&](const float* raw,const float* got,unsigned rows,unsigned cols) {
        for(unsigned t=0;t<rows;t++) {
            float peak=0x1p-118f;
            for(unsigned j=0;j<cols;j++)peak=std::max(peak,std::abs(raw[t*cols+j]));
            for(unsigned j=0;j<cols;j++){
                unsigned delta=t*cols+j;
                float b=nearbyintf(raw[delta]*(127.f/peak))*(peak*(1.f/127.f));
                if(!std::isfinite(got[delta]) || got[delta]!=(b+b)+b) {
                    fprintf(stderr,"mismatch cols %u at %u x %g ref %g got %g\\n",cols,delta,raw[delta],(b+b)+b,got[delta]);
                    die("row not exact");
                }
            }
        }
    };
''' +src[a:]
src=src.replace('if(base!=capture(1))die("byte difference");','''auto test=capture(1);
        if(memcmp(base.data(),test.data(),m*10*768*4)) die("expert product mismatch");
        std::vector<float> reduced(m*3072);
        sys.from_device(reduced.data(),ar.x,reduced.size()*4);
        compare_int8(x.data(),reduced.data(),m,3072);
        std::vector<float> vals(m*10*768),chosen(m*768),latent(m*768);
        sys.from_device(vals.data(),part,vals.size()*4);
        for(unsigned t=0;t<m;t++)memcpy(&chosen[t*768],&vals[t*10*768],768*4);
        la.m=la.norm.M=m;la.ar.count=m*(3072+768);
        for(unsigned rot=0;rot<3;rot++) {
            la.lat_first=rot*256;
            la.ar.seq=++lepoch;la.ar.tag=lepoch&65535;
            for(unsigned p=0;p<3;p++)la.ar.rx[p]=la.ar.tx[p]=lcells+((lepoch%2)*3+p)*per;
            q.dispatch(lkernel,la,true,m,1,1,256,0,true);q.submit();q.wait();
            if(*status)die("latent status");
            sys.from_device(latent.data(),la.ar.x+m*3072,m*768*4);
            compare_int8(chosen.data(),latent.data(),m,768);
            std::vector<float> norms(m*256);
            sys.from_device(norms.data(),la.norm.out,m*256*4);
            for(unsigned t=0;t<m;t++){
                double sum=0;
                for(unsigned j=0;j<768;j++)sum+=double(latent[768*t+j])*latent[768*t+j];
                for(unsigned j=0;j<256;j++) {
                    unsigned idx=rot*256+j;
                    double val=latent[t*768+idx]*gamma[idx]/sqrt(sum/768+1e-5);
                    if(!std::isfinite(norms[t*256+j]) || fabs(val-norms[t*256+j])>1e-4)die("norm");
                }
            }
        }''').replace('base!=capture(0)||base!=capture(1)','base!=capture(0)||test!=capture(1)')
Path('harness.inc').write_text(src)
