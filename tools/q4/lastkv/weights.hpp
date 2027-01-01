// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "tools/q4/lastkv/step.hpp"
#ifdef VJ_Q4_LONG_QSA
#include <openssl/sha.h>
#include <fstream>
#include <sstream>
#include <iomanip>
namespace vegajet::q4::lk {
// prepare.py emits 9 consecutive verified little-endian F32 rows in this order.
// Check the whole payload before use, not the human-readable pack header/filename.
inline void upload(vjhsa::Queue& q,std::vector<LastKVConsumerArgs>& rows_out) {
    constexpr size_t bytes=142156800;
    const char* path=std::getenv("VJ_Q4_LASTKV_SIDECAR");
    std::ifstream in(path,std::ios::binary);
    uint64_t header=0;
    if(!in.read(reinterpret_cast<char*>(&header),8)||!header||header>(16u<<20))vjhsa::die("invalid LastKV pack header");
    in.seekg(0,std::ios::end);
    if(in.tellg()!=std::streamoff(8+header+bytes))vjhsa::die("wrong LastKV pack size");
    in.seekg(8+header);std::vector<uint8_t> v(bytes);
    if(!in.read(reinterpret_cast<char*>(v.data()),v.size()))vjhsa::die("truncated LastKV pack");
    unsigned char hash[SHA256_DIGEST_LENGTH];SHA256(v.data(),v.size(),hash);
    std::ostringstream hex;for(auto u:hash)hex<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(u);
    if(hex.str()!="fce19d5b5e825a2809c8813629dbfaffba33b06543667390ec800dba0b9e8592")
        vjhsa::die("trained LastKV Preview payload mismatch");
    auto* p=static_cast<float*>(q.alloc(bytes));q.sys->to_device(p,v.data(),bytes);
    size_t off=0;auto take=[&](size_t n){auto* a=p+off;off+=n;return a;};
    rows_out.resize(10);
    for(unsigned i=0;i<10;++i)if(i!=donor_ord){
        auto& a=rows_out[i];a.nope=take(384*384);a.ra=take(128);a.rb=take(128);a.mv=take(512*512);
        a.qw1=take(16*192*128);a.qw3=take(16*192*128);a.qw2=take(16*128*384);
        a.ow1=take(16*512*128);a.owq=take(16*192*128);a.ow2=take(16*128*256);
    }
    if(off*4!=bytes)vjhsa::die("LastKV adapter layout size mismatch");
}
}
#endif
