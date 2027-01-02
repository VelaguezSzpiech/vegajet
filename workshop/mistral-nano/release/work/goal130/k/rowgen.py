from pathlib import Path
import os
s=(Path(os.environ['B'])/'rowtest.cpp').read_text()
s=s.replace('getenv("SINGLE")?1:3','1').replace('"long20_vj_m5n_overlap_m.co","vj_m5n_ar_mix_fast_m"','"finish/long20_vj_m5n_row_mix.co","vj_m5n_row_mix"')
s=s.replace('for(unsigned j=0;j<4;j++)send[i][j]=q[i].load("finish/long20_vj_m5n_row_mix.co","vj_m5n_row_mix"', 'for(unsigned j=0;j<1;j++)send[i][j]=q[i].load("../goal130/int8/long20_vj_m5n_row_mix_i8.co","vj_m5n_row_mix_i8"')
s=s.replace('for(unsigned m:{10,16,18,20,24,30})','for(unsigned m:{20,30})').replace('q[i].dispatch(pass?', 'if(pass!=2)q[i].dispatch(pass?')
i=s.index('    for(int p:{0,1})')
j=s.index('    std::vector<double> time',i)
s=s[:i]+'''    sys.to_device(mix[0].s,state.data(),3*N*4);
    run(2,1);
    std::vector<float> raw(m*3072),got(raw.size());
    sys.from_device(raw.data(),ar[0].x,raw.size()*4);
    for(int pass:{0,1}){
      run(pass,1);sys.from_device(got.data(),ar[0].x,got.size()*4);
      for(unsigned y=0;y<m;y++){
        float peak=0x1p-118f;
        for(unsigned t=0;t<3072;t++)peak=std::max(peak,std::abs(raw[y*3072+t]));
        for(unsigned t=0;t<3072;t++){
          unsigned z=y*3072+t;
          float a=raw[z];
          float b=pass?nearbyintf(a*(127.f/peak))*(peak*(1.f/127.f)):float((_Float16)a);
          if(!std::isfinite(got[z])||got[z]!=(b+b)+b){
            fprintf(stderr,"mismatch %u %u %g %g %g\\n",pass,z,a,b,got[z]);return 2;
          }
        }
      }
    }
''' +s[j:]
s=s.replace('auto v=run(p,4);','sys.to_device(mix[0].s,state.data(),3*N*4);auto v=run(p,1);')
Path('row.cpp').write_text(s)
