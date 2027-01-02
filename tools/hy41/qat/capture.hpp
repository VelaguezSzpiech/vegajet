// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_layout.hpp"
#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace vegajet::hy41::q07 {
constexpr std::array<unsigned,5> layers{25,29,33,37,41};
constexpr size_t stride = sizeof(float)*kDim;
static_assert(kLayers == 42 && kDim == 3072 && kPool == 4 && kKvRow == 576 &&
              std::endian::native == std::endian::little);
inline void require(bool b) { if (!b) throw std::runtime_error("Q07: invalid or incomplete capture"); }
struct Frame {
    uint32_t pos, token;
    float dense[6][kDim]; // normalized sparse attention inputs; normalized head input
    uint16_t kv[5][kKvRow]; // native latent + interleaved rope, half bits
};
static_assert(sizeof(Frame)==79496);
struct Capture {
    std::string dir;
    std::vector<Frame> rows;
    uint32_t prompt=0, budget=0, width=0, seen=0;
    bool active=false;
    void begin(const std::string& id, const std::vector<uint32_t>& ids, uint32_t n, bool eligible) {
        const char* root=std::getenv("HY41_Q07_PRIVATE_DIR");
        if (!root) return;
        struct stat st{};
        require(eligible && root[0]=='/' && !lstat(root,&st) && S_ISDIR(st.st_mode) &&
                st.st_uid==geteuid() && !(st.st_mode&077) && !ids.empty() && ids.size()<kTopPositions &&
                n && n<=kTopPositions-ids.size());
        dir=root;
        std::ifstream in(dir+"/request");
        std::string name, extra;
        uint32_t value;
        require((in>>name>>value) && name==id && value==n && id.starts_with("q07-"));
        for (auto t:ids) require((in>>value) && value==t && t<kVocab);
        require(!(in>>extra) && in.eof());
        prompt=ids.size(); budget=n; rows.reserve(prompt+n-1); active=true;
    }
    void pass(unsigned p, unsigned k, bool generated) {
        require(p==rows.size() && k && k<=4 && (generated ? p>=prompt && k==1 : p+k<=prompt));
        width=k; seen=0;
    }
    // cur is overwritten by the FFN. Snapshot before the first Q/KV projection,
    // not at the end of the layer and not from the final row of the pass.
    template<class Copy> void tap(unsigned layer, const char* what, unsigned row, Copy copy) {
        if (row || !what || std::strncmp(what,"q_a+kv_a",8)) return;
        for (unsigned j=0;j<layers.size();++j) if (layers[j]==layer) {
            require(j==seen++);
            for (unsigned m=0;m<width;++m) copy(m,(4*j+m)*stride);
        }
    }
    template<class B,class Down> void commit(unsigned p, unsigned m, unsigned token,
                                              const B& b, uint64_t dump, Down down) {
        require(seen==5 && p==rows.size() && m<width && token<kVocab && p<prompt+budget-1);
        Frame& f=rows.emplace_back(); f.pos=p; f.token=token;
        for (unsigned j=0;j<5;++j) {
            require(down(0,f.dense[j],dump+(4*j+m)*stride,stride));
            uint16_t tile[kKvRow][kPool];
            require(down(0,tile,b.sparse[layers[j]]+2*sparse_at(p-p%kPool,0),sizeof tile));
            for (unsigned d=0;d<kKvRow;++d) f.kv[j][d]=tile[d][p%kPool];
        }
        require(down(0,f.dense[5],b.cur,stride));
    }
    void finish(const std::vector<uint32_t>& ids,const std::vector<uint32_t>& made,bool complete) {
        require(complete && ids.size()==prompt && !made.empty() && made.size()<=budget &&
                rows.size()+1==prompt+made.size() && made.back()<kVocab);
        for (size_t i=0;i<rows.size();++i) require(rows[i].token==(i<prompt?ids[i]:made[i-prompt]));
        const uint32_t header[]={0x37305148,1,prompt,uint32_t(made.size()),made.back(),budget};
        const auto tmp=dir+"/rows.partial", dst=dir+"/rows.hq07";
        int fd=open(tmp.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
        require(fd>=0);
        const auto put=[&](const void* ptr,size_t n) {
            while (n) {
                ssize_t k=write(fd,ptr,n);
                if (k<=0) return false;
                ptr=static_cast<const char*>(ptr)+k; n-=k;
            }
            return true;
        };
        bool ok=put(header,sizeof header) && put(rows.data(),rows.size()*sizeof(Frame)) && !fsync(fd);
        require(!close(fd) && ok && !link(tmp.c_str(),dst.c_str()) && !unlink(tmp.c_str()));
        active=false;
    }
};
} // namespace vegajet::hy41::q07
