s=open('bench.cpp').read().replace(' Kernel base',''' Kernel pure[4],router=q.load("long20_vj_m5n_glue.co","vj_m5n_fmv_bf16",modules);
 for(int i=0;i<4;i++)pure[i]=q.load("pure/v00"+std::to_string(i)+".hsaco","pure5",modules);
 Kernel base''')
s=s.replace('6,7,-2','6,7,8,9,10,11,12,13,14,15,16,-2').replace('     unsigned split=', '''     if(id>=0&&id<8&&!(a.seg[0].flags))continue;
     if(id>=8&&(a.seg[0].flags || (m==8&&id<=11) || (id>=12&&!a.router_wgs)))continue;
     unsigned split=''').replace('        bool first=true;', '''        bool first=true;
        if(id>=8){
           if(id==12)q.dispatch(router,a.router,true,a.router_wgs,m);
           unsigned aux=id==13?4:8;
           for(unsigned j=0;j<m;){
             auto b=lane_tile(a,j);
             if(id==12||id==14||id==15||id==16)b.router_wgs=0;
             if(id==15)b.nseg--;
             if(id==13){
                auto c=b;c.gate_wgs=0;c.m=std::min(b.m,aux);
                q.dispatch(base[c.m],c,first,c.router_wgs);first=false;
                if(b.m>aux){c=lane_tile(a,j+aux);c.m=b.m-aux;c.gate_wgs=0;q.dispatch(base[c.m],c,first,c.router_wgs);}
                b.router_wgs=0;
             }
             unsigned groups=b.gate_wgs+b.router_wgs+(id>=12?b.seg[b.nseg-1].wg_end:0);
             if(id==16)groups=b.router_wgs=a.router_wgs,b.gate_wgs=0;
             if(groups){q.dispatch(base[b.m],b,first,groups);first=false;}
             j+=b.m;
           }
           if(id<12){
             auto b=a;unsigned end=0;
             for(unsigned j=0;j<b.nseg;j++)b.seg[j].wg_end=(end+=b.seg[j].rows);
             q.dispatch(pure[id-8],b,first,end,1,1,m/5*64);
           }
           return;
        }''').replace('int rep=tiles>500?2:12','int rep=tiles>500?3:24')
open('more.cpp','w').write(s)
