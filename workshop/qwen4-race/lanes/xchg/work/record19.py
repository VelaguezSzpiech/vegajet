# Use the draft lane's CPU fake queue/shape fixture, untouched, as an extra
# check on current coordinator headers. No queue creation or card calls.
import os,pathlib,subprocess as sp
P=pathlib.Path;O=P('/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg');R=P('/srv/dev/opt/therock-7.12')
s=P('../draft/work/record10.cpp').read_text();s=s[:s.index('int main()')]+'''int main(){
 for(auto key:{"KV_SPLIT","CACHE_PACKED","GTT_VERIFY","GTT_INPUTS","RAW_INPUTS","DENSE_ROWS","AR_PACKED","AR_SPLIT","AR_STRIPE","GDN_DEFER","GDN_FAST","HC_ROWS","MIX_HEAD","MIX_UP","MIX_FOUR","MIX_BF_ROWS","WIDE_SELECT","MOE_STREAM","MOE8","MOE_TILE","SHARED_ATTN","GTT_INPUTS","VALUES_FIXED","INDEX_PLANE","SCORES_FOUR","INDEX_LOCAL","SELECT_CUT"})setenv((std::string("VJ_Q4_")+key).c_str(),"1",1);
 setenv("VJ_Q4_SCAN_SPLIT","47",1);setenv("VJ_Q4_HOST_THREADS","2",1);setenv("VJ_Q4_MOE_STRIDE","2",1);
 Q4Instance e;e.ranks=3;e.max_seq=122880;e.max_seqs=30;e.rs.resize(3);Scratch s[3];
 for(U i=0;i<3;i++){s[i].init(e.rs[i],i);e.rs[i].k.scan_share.object=911;}
 for(auto& r:e.rs){auto& m=r.k.moe8;m.loaded=m.tile_loaded=m.stride_loaded=m.stream_loaded=true;m.stream4.object=113;m.quant.object=114;m.plan.object=115;m.stride_down5.object=116;}
 e.host.has_ple=e.host.tok_is_iq4_nl=e.host.ple_is_q8_0=true;e.host.ple_mmap_ptr=s[0].host[0].data();e.shared_inputs.pinned=s[0].host[0].data();
 using Clock=std::chrono::steady_clock;
 for(auto [n,m]:{std::pair{30u,52u},{16u,29u},{30u,60u},{9u,9u},{16u,16u},{16u,17u},{20u,30u},{24u,32u},{24u,37u},{24u,64u},{24u,96u}}){
  auto good=e.verify_shape(m,118082,n);Bytes ref[3];
  std::vector<double> elapsed[2];
  for(int j=0;j<90;j++)for(int k=0;k<2;k++){
   bool parallel=(j+k)&1;setenv("VJ_Q4_PAR_RECORD",parallel?"1":"0",1);
   e.ar_tag=63500+j; e.ar_seq=1;
   if(!j || k==0){e.prepare(good);assert(e.prepared);e.drop_prepared();assert(e.ar_tag==63500+j);}
   auto t=Clock::now(); e.record_step(good,true);auto dt=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
   if(j>=10)elapsed[parallel].push_back(dt);
   assert(e.ar_tag==63580+j && e.prep_raw && e.shared_inputs.prepared);
   for(U i=0;i<3;i++) {
    auto& q=e.rs[i].q;
    unsigned scans=0,sites=0;
    for(auto at=q.published;at<q.next;at++){
     auto* p=(hsa_kernel_dispatch_packet_t*)q.slot(at);
     if(p->kernel_object==103){auto& a=*(ArHcCombineKA*)p->kernarg_address;assert(a.ar.me==i && a.ar.tag==63500+j+sites/((m+31)/32));++sites;}
     if(p->kernel_object==911){auto& a=*(ScanShareKA*)p->kernarg_address;assert(a.tag==63500+j+8*scans+6);++scans;}
    }
    assert(scans==10 && sites==80*((m+31)/32));
    auto got=s[i].capture(e.rs[i]); if(k==0)ref[i]=got;else assert(ref[i]==got);
    q.discard();
   }
  }
  for(auto& t:elapsed)std::sort(t.begin(),t.end());
  printf("n=%u m=%u local record median %.2f -> %.2f us (p95 %.2f -> %.2f), bytes+scan+tags PASS\\n",n,m,elapsed[0][40],elapsed[1][40],elapsed[0][76],elapsed[1][76]);fflush(stdout);
 }
 puts("PASS 1980 host plans: identical launch and argument bytes, scan and exchange tags, cancellation");
}
'''
(O/'record19.cpp').write_text(s)
env=dict(os.environ,TMPDIR=str(O),VJ_Q4_MAX_ROWS='96',VJ_Q4_SCAN_SPLIT='47',VJ_Q4_CACHE_PACKED='1',VJ_Q4_KV_SPLIT='1',VJ_Q4_GTT_VERIFY='1',VJ_Q4_GTT_INPUTS='1',VJ_Q4_RAW_INPUTS='1',VJ_Q4_AR_SPLIT='1',VJ_Q4_AR_STRIPE='1')
sp.run(['nice','-n','19','g++','-std=c++20','-O2','-I'+str(O/'headers'),'-Isrc','-I'+str(R/'include'),O/'record19.cpp',*O.parents[1].glob('*.o'),'-L'+str(R/'lib'),'-lhsa-runtime64','-pthread','-Wl,-rpath,'+str(R/'lib'),'-o',O/'record19'],env=env,check=True)
sp.run(['nice','-n','19','taskset','-c','6-8',O/'record19'],env=env,check=True)
