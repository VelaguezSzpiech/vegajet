// DirectFile SHA-only probe and synthetic loader controls. No model writes.
#include <openssl/evp.h>
#include "core/hy41_loader.hpp"
#include <cassert>
#include <sys/mman.h>
using namespace vegajet::hy41;

int main(int argc, char** argv) {
    assert(argc == 4);
    const std::string mode(argv[1]);
    const char* path = argv[2];
    if (mode == "probe") {
        DirectFile f;
        std::string err;
        assert(f.open(path,&err));
        uint64_t at, bytes, unit, plane;
        auto ctx = EVP_MD_CTX_new();
        assert(ctx);
        while (scanf("%lu %lu %lu %lu", &at,&bytes,&unit,&plane)==4) {
            assert(unit && unit<=DirectFile::kBlock/2 && plane && !(plane%unit) && !(bytes%plane));
            uint64_t pos = 0;
            assert(f.stream(at,bytes,unit,[&](const uint8_t* p,uint64_t n) {
                while (n) {
                    if (pos%plane==0) assert(EVP_DigestInit_ex(ctx,EVP_sha256(),nullptr));
                    auto k = std::min(n,plane-pos%plane);
                    assert(EVP_DigestUpdate(ctx,p,k));
                    n-=k; p+=k; pos+=k;
                    if (pos%plane==0) {
                        unsigned char hash[32];
                        assert(EVP_DigestFinal_ex(ctx,hash,nullptr));
                        for (auto v:hash) printf("%02x",v);
                        puts("");
                    }
                }
                return true;
            },&err));
            assert(pos==bytes);
        }
        EVP_MD_CTX_free(ctx);
        return !feof(stdin);
    }
    int fd = open(path, O_RDONLY);
    assert(fd >= 0);
    if (mode == "mmap") { mmap(nullptr,4096,PROT_READ,MAP_PRIVATE,fd,0); return 1; }
    if (mode == "stream") { FILE* f = fopen(path,"rb"); if (f) fclose(f); return 1; }
    if (mode == "read") { char c; return read(fd,&c,1) != 1; }
    std::vector<uint8_t> reference;
    int ref = open(argv[3],O_RDONLY);
    assert(ref >= 0);
    reference.resize(lseek(ref,0,SEEK_END));
    assert(pread(ref,reference.data(),reference.size(),0) == ssize_t(reference.size()));
    close(ref);
    constexpr uint64_t start = 4096+32;
    auto check = [&](uint64_t at, size_t n) {
        std::vector<uint8_t> tmp(n);
        assert(pread64(fd,tmp.data(),n,at)==ssize_t(n));
        assert(!memcmp(tmp.data(),reference.data()+at,n));
    };
    if (mode == "split" || mode == "hole") {
        // Force one unit to be served in two calls. An unaligned tail can hide a one-byte hole.
        check(start + 13,reference.size() - start - 13);
        check(0,start + (mode == "split" ? 13 : 12));
        check(start + 13,77);
        return 0;
    }
    if (mode == "parallel") {
        auto first = std::async(std::launch::async, check, 0, reference.size()/2+97);
        check(reference.size()/2-43, reference.size()-reference.size()/2+43);
        first.get();
        return 0;
    }
    assert(mode == "direct");
    DirectFile f;
    std::string err;
    assert(f.open(path,&err));
    uint64_t at = start, heads = 0, chunks = 0, seen = 0;
    for (unsigned l=0; l<42; ++l) {
        for (auto t : layer_specs()) {
            if (t.field != &LayerWeights::k_b && t.field != &LayerWeights::v_b) continue;
            t = expected(t,l);
            uint64_t unit = t.cols/32*34, bytes = unit*t.rows*t.mats;
            std::vector<bool> used(t.mats);
            for (unsigned card=0; card<3; ++card) {
                auto c = cut_of(t,l,card);
                assert(c.rows==t.rows && c.cols==t.cols && c.m0+c.mats<=t.mats);
                for (unsigned i=c.m0;i<c.m0+c.mats;++i) used[i]=true;
            }
            for (bool b : used) assert(b);
            heads += t.mats;
            if (l!=0 && l!=2) continue;  // one fixture per K/V geometry
            uint64_t pos = 0;
            std::vector<uint8_t> packed(unit);
            assert(f.stream(at,bytes,unit,[&](const uint8_t* p,uint64_t n) {
                ++chunks;
                assert(n && n%unit==0 && pos+n<=bytes);
                assert(!memcmp(p,reference.data()+at+pos,n));
                for (uint64_t j=0;j<n;j+=unit) {
                    pack_row(packed.data(),p+j,cut_of(t,l,0),t.fmt);
                    for (unsigned b=0;b<t.cols/32;++b) {
                        assert(!memcmp(packed.data()+b*32,p+j+b*34+2,32));
                        assert(!memcmp(packed.data()+t.cols+b*2,p+j+b*34,2));
                    }
                }
                pos+=n;
                return true;
            },&err));
            assert(pos==bytes);
            seen+=t.mats;
            at+=bytes;
        }
    }
    assert(heads==4608 && seen==192 && chunks==5 && reference.size()==at+4096);
    check(start-9,127);
    check(at-11,66);
    printf("DirectFile: %lu chunks, %lu fixture heads, %lu heads in TP3 cuts\n",chunks,seen,heads);
}
