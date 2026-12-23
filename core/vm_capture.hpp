// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/vm_interp.hpp"
#include <algorithm>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>
namespace vegajet::vmcapture {
enum class DType : uint32_t { F32, I8 };
struct Boundary { uint32_t rank,index,layer,opcode; };
struct ActivationRange { uint32_t physical_rank; uint64_t address, bytes; };
struct Config { bool enabled=false; std::vector<Boundary> boundaries; uint32_t first_step=0,n_steps=0,max_samples=4096; uint64_t max_total_bytes=16u<<20,max_sample_bytes=1u<<20; };
struct Sample { uint32_t step,layer,rank,index,output,opcode; DType dtype; std::vector<uint8_t> data; };
class Capture {
 public:
 explicit Capture(Config c) noexcept : cfg_(std::move(c)) {
  try {
   if (!cfg_.enabled) return;
   if (!cfg_.n_steps || cfg_.boundaries.empty() || !cfg_.max_samples || cfg_.max_samples>4096 ||
       !cfg_.max_total_bytes || cfg_.max_total_bytes>(16u<<20) || !cfg_.max_sample_bytes ||
       uint64_t(cfg_.first_step)+cfg_.n_steps>uint64_t(UINT32_MAX)+1) { fail("invalid config"); return; }
   for(size_t i=0;i<cfg_.boundaries.size();++i) {
    const auto& b=cfg_.boundaries[i];
    if(b.opcode!=vm::ActMulQ8 && b.opcode!=vm::ArResRmsQ8 && b.opcode!=vm::QuantizeF32) { fail("invalid opcode"); return; }
    for(size_t j=0;j<i;++j) if(b.rank==cfg_.boundaries[j].rank && b.index==cfg_.boundaries[j].index) { fail("duplicate boundary"); return; }
   }
   hit_.resize(cfg_.boundaries.size());
  } catch (...) { fail("allocation failure"); }
 }
 void on_op(uint32_t rank,size_t index,const vm::VjVmOpDesc& op,const vminterp::Memory& mem,uint64_t step) noexcept {
  collect(rank,index,op,step,
          [&](uint64_t va,size_t n){ return mem.contains(va,n); },
          [&](uint64_t va,std::vector<uint8_t>& dst){
           const auto* p=mem.raw(va,dst.size());
           std::copy_n(p,dst.size(),dst.begin()); return true;
          });
 }
 // Only at a completed dispatch, before scratch is reused. The caller supplies
 // live activation allocations, never a whole arena or weight mappings.
 template<class Backend>
 void on_completed_op(uint32_t rank,size_t index,const vm::VjVmOpDesc& op,Backend& backend,
                      uint32_t physical,const std::vector<ActivationRange>& ranges,uint64_t step) noexcept {
  collect(rank,index,op,step,
          [&](uint64_t va,size_t n){
           if(physical>=backend.ranks() || va>UINT64_MAX-n) return false;
           for(const auto& r:ranges) {
            if(r.physical_rank==physical && r.address && r.address<=va && r.bytes<=UINT64_MAX-r.address &&
               n<=r.bytes && va-r.address<=r.bytes-n) return true;
           }
           return false;
          },
          [&](uint64_t va,std::vector<uint8_t>& dst){
           std::string why;
           return backend.download(physical,dst.data(),va,dst.size(),&why);
          });
 }
 private:
 template<class Contains,class Read>
 void collect(uint32_t rank,size_t index,const vm::VjVmOpDesc& op,uint64_t step,Contains contains,Read read) noexcept {
  if(!cfg_.enabled || !ok() || finished_) return;
  try {
   if (observed_ && step<observed_step_) { fail("decreasing step"); return; }
   observed_=true; observed_step_=step;
   const uint64_t end=uint64_t(cfg_.first_step)+cfg_.n_steps;
   if(step<cfg_.first_step || step>=end) return;
   if(!started_) { if(step!=cfg_.first_step) { fail("missing step"); return; } started_=true; current_=step; }
   else if(step>current_) {
    if(!covered() || step!=current_+1) { fail("missing boundary or step"); return; }
    current_=step; for(auto& h:hit_) h=0;
   }
   size_t k=0; for(;k<cfg_.boundaries.size();++k) if(cfg_.boundaries[k].rank==rank && cfg_.boundaries[k].index==index) break;
   if(k==cfg_.boundaries.size()) return;
   const auto& b=cfg_.boundaries[k];
   if(op.opcode!=b.opcode) { fail("opcode mismatch"); return; }
   if(hit_[k]) { fail("duplicate boundary hit"); return; }
   uint32_t allowed=vm::BarrierAfter;
   if(op.opcode==vm::QuantizeF32) allowed|=vm::CanonicalQ8_1;
   if(op.opcode==vm::ActMulQ8) allowed|=vm::GeGluActivation|vm::SwigluClamp;
   if((op.flags & ~allowed) || op.rows!=1 || !op.cols) { fail("unsupported descriptor"); return; }
   struct Out { uint64_t addr,len; DType dtype; } out[3]; size_t n;
   const uint64_t cols=op.cols, scales=((cols+31)/32)*4;
   if(op.opcode==vm::ActMulQ8) { out[0]={op.ptr2,cols,DType::I8}; out[1]={op.ptr3,scales,DType::F32}; n=2; }
   else if(op.opcode==vm::QuantizeF32) {
    out[0]={op.ptr1,cols,DType::I8}; out[1]={op.ptr2,scales,DType::F32}; out[2]={op.ptr3,cols*4,DType::F32}; n=3;
   }
   else { out[0]={op.ptr1,cols*4,DType::F32}; out[1]={op.ptr3,cols,DType::I8}; out[2]={op.ptr4,scales,DType::F32}; n=3; }
   uint64_t total=0;
   if(n>cfg_.max_samples-samples_.size()) { fail("sample cap"); return; }
   for(size_t i=0;i<n;++i) {
    const auto& x=out[i];
    if(!x.addr || (x.dtype==DType::F32 && (x.addr%4))) { fail("unsupported pointer alignment"); return; }
    if(x.len>cfg_.max_sample_bytes || x.len>cfg_.max_total_bytes-total) { fail("byte cap"); return; }
    total+=x.len;
   }
   if(total>cfg_.max_total_bytes-bytes_) { fail("byte cap"); return; }
   for(size_t i=0;i<n;++i) if(!contains(out[i].addr,out[i].len)) { fail("unmapped range"); return; }
   std::vector<Sample> pending; pending.reserve(n);
   for(size_t i=0;i<n;++i) {
    Sample s{static_cast<uint32_t>(step),b.layer,rank,static_cast<uint32_t>(index),static_cast<uint32_t>(i),op.opcode,out[i].dtype,{}};
    s.data.resize(out[i].len);
    if(!read(out[i].addr,s.data)) { fail("activation read failed"); return; }
    pending.push_back(std::move(s));
   }
   samples_.reserve(samples_.size()+n);
   for(auto& s:pending) samples_.push_back(std::move(s));
   bytes_+=total; hit_[k]=1;
  } catch (...) { fail("capture failure"); }
 }
 public:
 bool finish(std::string* why) noexcept {
  if(cfg_.enabled && !finished_ && ok()) {
   if(!started_ || current_+1!=uint64_t(cfg_.first_step)+cfg_.n_steps) fail("incomplete window");
   else if(!covered()) fail("missing boundary");
  }
  finished_=true;
  if(why) try { *why=error_; } catch (...) { return false; }
  return ok();
 }
 bool enabled() const noexcept { return cfg_.enabled; }
 bool ok() const noexcept { return error_[0]=='\0'; }
 const char* error() const noexcept { return error_; }
 const std::vector<Sample>& samples() const noexcept { return samples_; }
 uint64_t bytes() const noexcept { return bytes_; }
 private:
 void fail(const char* e) noexcept { if(ok()) error_=e; }
 bool covered() const noexcept { for(auto h:hit_) if(!h) return false; return true; }
 Config cfg_; const char* error_=""; std::vector<uint8_t> hit_; std::vector<Sample> samples_; uint64_t bytes_=0,current_=0,observed_step_=0; bool started_=false,observed_=false,finished_=false;
};
// Backend must outlive the guard and capture; no ownership of either is taken.
class TraceGuard {
 using Callback=std::function<void(uint32_t,size_t,const vm::VjVmOpDesc&)>;
 Callback* slot_=nullptr;
 explicit TraceGuard(Callback* slot):slot_(slot) {}
 public:
 TraceGuard()=default; TraceGuard(const TraceGuard&)=delete; TraceGuard& operator=(const TraceGuard&)=delete;
 TraceGuard(TraceGuard&& other) noexcept :slot_(other.slot_) { other.slot_=nullptr; }
 ~TraceGuard() { if(slot_) *slot_=nullptr; }
 explicit operator bool() const noexcept { return slot_!=nullptr; }
 template<class Backend> static TraceGuard attach(Backend& be,Capture& cap,std::string* why=nullptr) noexcept {
  try {
   if(!cap.enabled() || !cap.ok() || be.trace) { if(why) *why="capture disabled, invalid, or trace occupied"; return {}; }
   be.trace=[&be,&cap](uint32_t r,size_t i,const vm::VjVmOpDesc& op) noexcept { cap.on_op(r,i,op,be.memory(),be.stats().tokens); };
   return TraceGuard(&be.trace);
  } catch (...) { if(why) try { *why="trace attachment failure"; } catch (...) {} return {}; }
 }
};
}
