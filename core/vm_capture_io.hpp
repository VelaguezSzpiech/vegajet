// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/vm_capture.hpp"
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
namespace vegajet::vmcapture {
// Finish validates complete coverage before any file is opened.
inline bool write_capture(Capture& c, const std::string& dir, const std::string& name, std::string* why=nullptr) noexcept {
 int d=-1, f=-1; bool created=false;
 auto error=[&]() noexcept { if(f>=0) ::close(f); if(created && d>=0) ::unlinkat(d,name.c_str(),0); if(d>=0) ::close(d); if(why) try {*why="capture write refused";} catch(...) {} return false; };
 try {
  if(!c.enabled() || !c.finish(nullptr) || name.empty() || name=="." || name==".." || name.find('/')!=std::string::npos || name.find('\0')!=std::string::npos) return error();
  d=::open(dir.c_str(),O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC); struct stat st{};
  if(d<0 || ::fstat(d,&st) || st.st_uid!=::geteuid() || (st.st_mode&077)) return error();
  f=::openat(d,name.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600); if(f<0) return error(); created=true;
  auto put=[&](const void* ptr,size_t n) { auto p=static_cast<const unsigned char*>(ptr); while(n) { ssize_t k=::write(f,p,n); if(k<0 && errno==EINTR) continue; if(k<=0) return false; p+=k; n-=size_t(k); } return true; };
  auto num=[&](uint64_t x,unsigned n) { unsigned char b[8]; for(unsigned i=0;i<n;++i)b[i]=static_cast<unsigned char>(x>>(8*i)); return put(b,n); };
  const unsigned char magic[8]={'V','J','C','A','P',0,0,1};
  if(!put(magic,8)||!num(1,4)||!num(c.samples().size(),4)||!num(c.bytes(),8)) return error();
  for(const auto& s:c.samples()) if(!num(s.step,4)||!num(s.layer,4)||!num(s.rank,4)||!num(s.index,4)||!num(s.output,4)||!num(s.opcode,4)||!num(static_cast<uint32_t>(s.dtype),4)||!num(0,4)||!num(s.data.size(),8)||!put(s.data.data(),s.data.size())) return error();
  if(::close(f)) { f=-1; return error(); } f=-1; created=false; ::close(d); d=-1; return true;
 } catch(...) { return error(); }
}
}
