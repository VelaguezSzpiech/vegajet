// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <sstream>
#include <string>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <openssl/sha.h>

namespace vegajet::m5n {
// Every lane owns its KV rows. One checkpoint per lane restores the GDP
// rings and MTP hidden state at the last full chunk before prompt end.
struct ResidentPrefix {
    std::vector<int> tokens;
    uint32_t match(const std::vector<int>& ids) const {
        return ids.size() > tokens.size() && std::equal(tokens.begin(), tokens.end(), ids.begin())
            ? uint32_t(tokens.size()) : 0;
    }
    void save(const std::vector<int>& ids, uint32_t count) {
        tokens.assign(ids.begin(), ids.begin() + count);
    }
};
}

namespace vegajet::m5n {
// The verified installation's checksum identifies the model. Bind the actual
// file identity too, so replacing or touching a GGUF invalidates the cache
// without scanning 52 GiB of weights before a returning request.
inline std::string session_model_key(const std::filesystem::path& path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) || !S_ISREG(st.st_mode)) return {};
    std::ifstream sums(path.parent_path() / "SHA256SUMS");
    std::string sha, name;
    while (sums >> sha >> name) {
        if (name != path.filename() || sha.size()!=64 ||
            sha.find_first_not_of("0123456789abcdefABCDEF")!=std::string::npos) continue;
        std::ostringstream key;
        key << sha << '/' << st.st_dev << '/' << st.st_ino << '/' << st.st_size
            << '/' << st.st_mtim.tv_sec << '/' << st.st_mtim.tv_nsec
            << '/' << st.st_ctim.tv_sec << '/' << st.st_ctim.tv_nsec;
        return key.str();
    }
    return {};
}

// A changed executable, command line, runtime feature flag or code object
// invalidates a persistent image. Hashes of these small files are computed
// once, before the first cache lookup. Model weights use the checked manifest.
inline std::string session_build_key(bool snapshot=false) {
    std::ifstream cmd("/proc/self/cmdline",std::ios::binary);
    std::string key, arg, previous;
    std::filesystem::path kernels;
    while(std::getline(cmd,arg,'\0')) {
        if(snapshot && arg=="--save-prefix") continue;
        if(previous=="--kernels") kernels=arg;
        previous=arg;
        key+=arg;
        key.push_back('\0');
    }
    std::vector<std::string> flags;
    for(char** item=environ; *item; ++item)
        if(!std::strncmp(*item,"M5N_",4)) flags.emplace_back(*item);
    std::sort(flags.begin(),flags.end());
    for(const auto& flag:flags) key.append(flag).push_back('\0');
    if(kernels.empty()) kernels=std::filesystem::read_symlink("/proc/self/exe").parent_path();
    std::vector<std::filesystem::path> objects{"/proc/self/exe"};
    for(const auto& item:std::filesystem::directory_iterator(kernels))
        if(item.path().extension()==".co") objects.push_back(item.path());
    if(objects.size()==1) return {};
    std::sort(objects.begin(),objects.end());
    for(const auto& path:objects) {
        const auto n=std::filesystem::file_size(path);
        if(!n || n>(32u<<20)) return {};
        std::vector<unsigned char> data(n);
        unsigned char digest[SHA256_DIGEST_LENGTH];
        std::ifstream in(path,std::ios::binary);
        if(!in.read(reinterpret_cast<char*>(data.data()),n) || !SHA256(data.data(),n,digest)) return {};
        key+=path.string();
        key.append(reinterpret_cast<char*>(digest),sizeof(digest));
    }
    return key;
}

inline bool session_ram_room(size_t additional) {
    // Limit host-side pressure even when multiple disjoint jobs share RAM.
    std::ifstream mem("/proc/meminfo");
    std::string field,unit;
    uint64_t count=0;
    while(mem>>field>>count>>unit) {
        if(field=="MemAvailable:" && unit=="kB")
            return count*1024u > additional + (uint64_t(6)<<30);
    }
    return false;
}

// One disk writer, CPU only. The copy passed to it references immutable
// SavedPages, never a live lane or GPU pointer. A full writer drops a spill
// instead of blocking another prompt or growing an unbounded page backlog.
template<class Image>
class SessionDisk {
    using Saved = decltype(Image::root);
    using Layout = std::vector<std::pair<size_t,size_t>>;
    using Tag = std::array<int, SHA256_DIGEST_LENGTH / sizeof(int)>;
    static_assert(sizeof(Tag)==SHA256_DIGEST_LENGTH && sizeof(int)==4);
    struct Slot { ResidentPrefix prefix; uint64_t age=0; };
    std::array<Slot,10> slots{};
    Tag tag{};
    int fd=-1;
    size_t pending=0;
    uint64_t clock=0;
    std::future<ResidentPrefix> writer;
    std::string path(size_t i) const {
        return "/proc/self/fd/"+std::to_string(fd)+"/nano-"+std::to_string(i)+".prefix";
    }
    // Return a representative for every plane. Non-row (GDP/conv/hidden)
    // planes are always unique. Only an exact three-rank match permits
    // storing KV and index pages once. Other geometries use the full image.
    static Layout compact_layout(const Layout& full,std::vector<size_t>& map) {
        Layout compact;
        const size_t stride=full.size()/3;
        if(!stride || full.size()!=3*stride) return {};
        for(size_t i=0;i<full.size();++i) {
            if(full[i].second && i>=stride) {
                if(full[i]!=full[i%stride]) return {};
                map.push_back(map[i%stride]);
            } else {
                map.push_back(compact.size());
                compact.push_back(full[i]);
            }
        }
        return compact.size()<full.size() ? compact : Layout{};
    }
    static void deduplicate(Saved& state, Layout& layout) {
        std::vector<size_t> map;
        auto compact=compact_layout(layout,map);
        if(compact.empty() || state.planes.size()!=map.size()) return;
        decltype(state.planes) unique;
        for(size_t i=0;i<map.size();++i) {
            const auto& plane=state.planes[i];
            if(map[i]==unique.size()) {
                unique.push_back(plane);
                continue;
            }
            const auto& original=unique[map[i]];
            if(plane.bytes!=original.bytes || plane.pages.size()!=original.pages.size()) return;
            for(size_t j=0;j<plane.pages.size();++j)
                if(*plane.pages[j]!=*original.pages[j]) return;
        }
        state.planes=std::move(unique);
        layout=std::move(compact);
    }
    void poll(bool wait=false) {
        if (!writer.valid() || (!wait && writer.wait_for(std::chrono::seconds(0))!=std::future_status::ready)) return;
        try {
            auto result=writer.get();
            if (!result.tokens.empty()) {
                slots[pending]={std::move(result),++clock};
                return;
            }
        } catch (const std::exception&) {}
        std::fprintf(stderr,"Nano disk cache write failed, keeping RAM checkpoints\n");
    }
public:
    bool attempted=false;
    SessionDisk()=default;
    SessionDisk(const SessionDisk&)=delete;
    SessionDisk& operator=(const SessionDisk&)=delete;
    ~SessionDisk() { finish(); if(fd>=0) ::close(fd); }
    void finish() { poll(true); } // orderly shutdown and CPU tests only
    bool enabled() const { return fd>=0; }
    bool open(const std::string& directory,const std::string& identity,uint32_t capacity) {
        if (attempted) return enabled();
        attempted=true;
        if (identity.empty() || !SHA256(reinterpret_cast<const unsigned char*>(identity.data()),
                                       identity.size(),reinterpret_cast<unsigned char*>(tag.data()))) return false;
        int d=::open(directory.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
        if(d<0) return false;
        struct stat st{};
        if (::fstat(d,&st) || st.st_uid!=geteuid() || (st.st_mode&077) || ::flock(d,LOCK_EX|LOCK_NB)) {
            ::close(d);
            return false;
        }
        fd=d;
        // Only bounded token metadata is loaded at startup. The entire
        // image must pass PrefixFile's digest before any device writes.
        for(size_t i=0;i<slots.size();++i) {
            typename Image::File file{::open(path(i).c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK)};
            std::array<uint64_t,3> header{};
            Tag got{};
            if(file.fd<0 || ::fstat(file.fd,&st) || !S_ISREG(st.st_mode) ||
               st.st_uid!=geteuid() || (st.st_mode&077) ||
               !Image::transfer(file.fd,header.data(),sizeof(header),false) ||
               header[0]!=0x4e414e4f50584601ULL || header[1]<=tag.size() ||
               header[1]>=uint64_t(capacity)+tag.size() || (header[1]-tag.size())%32 ||
               !Image::transfer(file.fd,got.data(),sizeof(got),false) || got!=tag) continue;
            ResidentPrefix p;
            p.tokens.resize(header[1]-tag.size());
            if(!Image::transfer(file.fd,p.tokens.data(),p.tokens.size()*sizeof(int),false)) continue;
            slots[i]={std::move(p),++clock};
        }
        return true;
    }
    bool spill(const Saved& saved, const Layout& geometry) {
        if(!enabled() || saved.compressed() || saved.prefix.tokens.empty() ||
           saved.exact_rows!=saved.prefix.tokens.size() || saved.exact_rows%32) return false;
        poll();
        if(writer.valid()) return false;
        size_t slot=0;
        for(size_t i=0;i<slots.size();++i) {
            if(slots[i].prefix.tokens==saved.prefix.tokens) return false;
            if(slots[i].age<slots[slot].age) slot=i;
        }
        pending=slot;
        try {
            writer=std::async(std::launch::async,[s=saved,geometry=Layout(geometry),tag=tag,file=path(slot),directory=fd]() mutable {
                deduplicate(s,geometry);
                uint64_t required=(uint64_t(5)<<30)+sizeof(uint64_t)*3+sizeof(tag)+
                                  sizeof(int)*s.prefix.tokens.size()+SHA256_DIGEST_LENGTH;
                for(auto [bytes,row] : geometry) required+=bytes;
                struct statvfs space{};
                if(::fstatvfs(directory,&space) || uint64_t(space.f_bavail)*space.f_frsize < required)
                    return ResidentPrefix{};
                Image image;
                image.path=file;
                s.prefix.tokens.insert(s.prefix.tokens.begin(),tag.begin(),tag.end());
                if(!image.image(s,true,geometry,true)) return ResidentPrefix{};
                s.prefix.tokens.erase(s.prefix.tokens.begin(),s.prefix.tokens.begin()+tag.size());
                return std::move(s.prefix);
            });
        } catch (const std::exception&) { return false; }
        return true;
    }
    template<class Geometry>
    bool load(const std::vector<int>& ids, Saved& out, Geometry geometry) {
        if(!enabled()) return false;
        poll();
        size_t best=0;
        uint32_t rows=0;
        for(size_t i=0;i<slots.size();++i) {
            const auto n=slots[i].prefix.match(ids);
            if(n>rows) best=i,rows=n;
        }
        if(!rows) return false;
        Image image;
        image.path=path(best);
        Saved tmp;
        tmp.prefix=slots[best].prefix;
        tmp.prefix.tokens.insert(tmp.prefix.tokens.begin(),tag.begin(),tag.end());
        auto layout=geometry(rows);
        if(layout.empty()) return false;
        std::array<uint64_t,3> header{};
        typename Image::File file{::open(image.path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK)};
        if(file.fd<0 || !Image::transfer(file.fd,header.data(),sizeof(header),false)) return false;
        std::vector<size_t> map;
        if(header[2]!=layout.size()) layout=compact_layout(layout,map);
        if(layout.empty() || header[2]!=layout.size() || !image.image(tmp,false,layout)) {
            slots[best]={};
            return false;
        }
        if(!map.empty()) {
            auto unique=std::move(tmp.planes);
            tmp.planes.clear();
            for(size_t i:map) tmp.planes.push_back(unique.at(i));
        }
        tmp.prefix=slots[best].prefix;
        tmp.exact_rows=rows;
        out=std::move(tmp);
        slots[best].age=++clock;
        return true;
    }
};
}
