// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_capture.hpp"
#include "core/vm_interp_backend.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
using namespace vegajet;
using namespace vmcapture;
static Config config(uint32_t count=1) { Config c; c.enabled=true; c.n_steps=count; c.boundaries.push_back({0,7,3,vm::ActMulQ8}); return c; }
static vm::VjVmOpDesc act() { vm::VjVmOpDesc o{}; o.opcode=vm::ActMulQ8; o.rows=1; o.cols=40; o.ptr2=0x1000; o.ptr3=0x2000; return o; }
static void fire(Capture& c, vminterp::Memory& m, vm::VjVmOpDesc o, uint64_t s=0,size_t index=7) { c.on_op(0,index,o,m,s); }
int main() {
 static_assert(noexcept(std::declval<Capture&>().on_op(0,0,std::declval<const vm::VjVmOpDesc&>(),std::declval<const vminterp::Memory&>(),0)));
 vminterp::Memory mem; auto* a=mem.add_region(0x1000,256); for(unsigned i=0;i<256;++i)a[i]=uint8_t(i); mem.add_region(0x2000,8); mem.add_region(0x3000,256);
 auto op=act();
 {
  auto cfg=config(); cfg.boundaries[0].opcode=vm::QuantizeF32;
  auto q=op; q.opcode=vm::QuantizeF32; q.flags=vm::CanonicalQ8_1;
  q.ptr1=0x1000; q.ptr2=0x2000; q.ptr3=0x3000;
  Capture quant(cfg); fire(quant,mem,q);
  assert(quant.finish(nullptr) && quant.samples().size()==3 && quant.bytes()==208);
  assert(quant.samples()[0].data[39]==39 && quant.samples()[1].data.size()==8 && quant.samples()[2].data.size()==160);
  q.flags=vm::Sub4Activation;
  Capture wrong(cfg); fire(wrong,mem,q); assert(!wrong.ok() && wrong.samples().empty());
 }
 { Capture c(config()); fire(c,mem,op); assert(c.samples().size()==2 && c.bytes()==48); assert(c.samples()[0].data[39]==39 && c.samples()[1].data.size()==8); assert(c.samples()[0].layer==3 && c.samples()[1].output==1 && c.finish(nullptr)); }
 { auto cfg=config(); cfg.boundaries[0].opcode=vm::ArResRmsQ8; Capture c(cfg); auto x=op; x.opcode=vm::ArResRmsQ8; x.cols=64; x.ptr1=0x3000; x.ptr3=0x1000; x.ptr4=0x2000; fire(c,mem,x); assert(c.samples().size()==3 && c.samples()[0].data.size()==256 && c.samples()[1].data.size()==64 && c.samples()[2].data.size()==8); assert(c.finish(nullptr)); }
 { Capture c(config()); fire(c,mem,op,0,8); assert(c.ok() && c.samples().empty()); fire(c,mem,op); assert(c.finish(nullptr)); }
 { Capture c(config()); auto x=op; x.opcode=vm::GemvQ8Dp4a; fire(c,mem,x); fire(c,mem,op); assert(!c.ok() && std::strstr(c.error(),"opcode") && c.samples().empty() && !c.finish(nullptr)); }
 for(uint32_t f:{uint32_t(vm::Sub4Activation),uint32_t(vm::CanonicalQ8_1),uint32_t(vm::ExpertIndexed),1u<<31}) { Capture c(config()); auto x=op; x.flags=f; fire(c,mem,x); assert(!c.ok() && c.samples().empty()); }
 for(uint32_t f:{uint32_t(vm::GeGluActivation),uint32_t(vm::SwigluClamp),uint32_t(vm::BarrierAfter)}) { Capture c(config()); auto x=op; x.flags=f; fire(c,mem,x); assert(c.finish(nullptr)); }
 for(int bad=0;bad<6;++bad) { Capture c(config()); auto x=op; if(bad==0)x.rows=2; if(bad==1)x.cols=0; if(bad==2)x.ptr3=0; if(bad==3)x.ptr3=0x4000; if(bad==4)x.ptr3=0x2004; if(bad==5)x.ptr3=0x2001; fire(c,mem,x); assert(!c.ok() && c.samples().empty()); }
 for(int bad=0;bad<4;++bad) { auto cfg=config(); if(bad==0) cfg.max_samples=1; if(bad==1)cfg.max_total_bytes=47; if(bad==2)cfg.max_sample_bytes=39; auto x=op; if(bad==3)x.cols=UINT32_MAX; Capture c(cfg); fire(c,mem,x); assert(!c.ok() && c.samples().empty()); }
 { auto cfg=config(); cfg.boundaries.push_back({0,8,3,vm::ActMulQ8}); cfg.max_samples=3; Capture c(cfg); fire(c,mem,op); fire(c,mem,op,0,8); assert(!c.ok() && c.samples().size()==2); }
 { Capture c(config(2)); fire(c,mem,op,0,8); fire(c,mem,op,1); assert(!c.ok() && std::strstr(c.error(),"missing")); }
 { Capture c(config()); fire(c,mem,op); fire(c,mem,op); assert(!c.ok() && std::strstr(c.error(),"duplicate")); }
 { Capture c(config(2)); fire(c,mem,op); assert(!c.finish(nullptr) && std::strstr(c.error(),"incomplete")); }
 { auto cfg=config(); cfg.first_step=2; Capture c(cfg); fire(c,mem,op,1); fire(c,mem,op,2); fire(c,mem,op,3); assert(c.samples().size()==2 && c.finish(nullptr)); }
 { auto cfg=config(); cfg.first_step=2; Capture c(cfg); fire(c,mem,op,3); fire(c,mem,op,2); assert(!c.ok()); }
 for(int bad=0;bad<4;++bad) { auto cfg=config(); if(bad==0)cfg.boundaries.push_back(cfg.boundaries[0]); if(bad==1)cfg.n_steps=0; if(bad==2)cfg.max_samples=4097; if(bad==3)cfg.max_total_bytes=(16u<<20)+1; Capture c(cfg); assert(!c.ok()); }
 { vmengine::InterpBackend be(1,1u<<20); Capture disabled(Config{}); auto g=TraceGuard::attach(be,disabled); assert(!g && !be.trace); fire(disabled,mem,op); assert(disabled.samples().empty() && disabled.bytes()==0); }
 { vmengine::InterpBackend be(1,1u<<20); auto& bm=const_cast<vminterp::Memory&>(be.memory()); bm.add_region(0x1000,40); bm.add_region(0x2000,8); Capture c(config()); { auto guard=TraceGuard::attach(be,c); assert(guard && be.trace); be.trace(0,7,op); assert(c.samples().size()==2 && c.finish(nullptr)); auto second=TraceGuard::attach(be,c); assert(!second); } assert(!be.trace); }
 // Logical ranks need not be in physical backend order. A failed transfer must
 // never publish just the first output of a boundary.
 struct Probe : vmengine::MockBackend {
  Probe() : MockBackend(2, 1u<<20, {}) {}
  unsigned reads=0, reject=0;
  bool download(uint32_t rank, void* dst, uint64_t, size_t n, std::string*) override {
   if (++reads==reject) return false;
   std::memset(dst, 10+rank, n); return true;
  }
 } probe;
 auto cfg=config(); cfg.boundaries.push_back({1,7,3,vm::ActMulQ8});
 Capture pair(cfg);
 const std::vector<ActivationRange> outputs{{1,op.ptr2,40},{1,op.ptr3,8},{0,op.ptr2,40},{0,op.ptr3,8}};
 pair.on_completed_op(0,7,op,probe,1,outputs,0);
 pair.on_completed_op(1,7,op,probe,0,outputs,0);
 assert(pair.finish(nullptr) && pair.samples().size()==4 && probe.reads==4);
 assert(pair.samples()[0].data[0]==11 && pair.samples()[2].data[0]==10 && pair.samples()[2].rank==1);
 Capture off(Config{}); off.on_completed_op(0,7,op,probe,1,outputs,0);
 Capture denied(config()); denied.on_completed_op(0,7,op,probe,1,{{1,op.ptr2,40},{0,op.ptr3,8}},0);
 assert(!denied.ok() && probe.reads==4);
 Capture failed(config()); probe.reject=6; failed.on_completed_op(0,7,op,probe,1,outputs,0);
 assert(!failed.finish(nullptr) && failed.samples().empty() && failed.bytes()==0 && probe.reads==6);
 std::cout << "U1-U11,U13 and callback passed\n";
}
