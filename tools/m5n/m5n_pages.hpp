// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include <string>
#include <stdexcept>
#include <cstdio>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <openssl/sha.h>
#include "tools/m5n/m5n_resident.hpp"
namespace vegajet::m5n {
// Host page pool. Forks reference immutable pages. An extension only
// allocates new tail pages. GPU transfers still use driver-owned staging.
struct SavedPages {
    using Page = std::shared_ptr<const std::vector<uint8_t>>;
    struct Plane {
        std::vector<Page> pages;
        size_t bytes = 0;
        // Only parked host states may have this FP32 prefix encoded as signed
        // INT8 blocks. The trailing MTP hidden row is always stored verbatim.
        size_t q8_bytes = 0;
        static constexpr size_t width = 128;
        static constexpr size_t block_bytes = width * sizeof(float);
        static constexpr size_t packed_bytes = width + sizeof(float);
        void pack(const std::vector<uint8_t>& raw) {
            if (q8_bytes > bytes || raw.size() != bytes || q8_bytes % block_bytes)
                throw std::invalid_argument("unaligned GDP state");
            const size_t count = q8_bytes / block_bytes;
            std::vector<uint8_t> encoded(count * packed_bytes + (bytes - q8_bytes));
            for (size_t block = 0; block < count; ++block) {
                float values[width];
                std::memcpy(values, raw.data() + block * block_bytes, block_bytes);
                float peak = 0;
                for (float v : values) {
                    if (!std::isfinite(v)) throw std::runtime_error("nonfinite GDP state");
                    peak = std::max(peak, std::abs(v));
                }
                int8_t codes[width];
                for (size_t j = 0; j < width; ++j) {
                    const float x = peak ? (values[j] / peak) * 127.f : 0;
                    codes[j] = int8_t(std::clamp(std::round(x), -127.f, 127.f));
                }
                auto* out = encoded.data() + block * packed_bytes;
                std::memcpy(out, &peak, sizeof(peak));
                std::memcpy(out + sizeof(peak), codes, width);
            }
            std::copy(raw.begin() + q8_bytes, raw.end(), encoded.begin() + count * packed_bytes);
            pages.emplace_back(std::make_shared<const std::vector<uint8_t>>(std::move(encoded)));
        }
        void unpack(std::vector<uint8_t>& raw) const {
            const size_t count = q8_bytes / block_bytes;
            if (q8_bytes > bytes || q8_bytes % block_bytes || pages.size() != 1 ||
                pages.front()->size() != count * packed_bytes + (bytes - q8_bytes))
                throw std::runtime_error("bad packed GDP state");
            raw.resize(bytes);
            const auto& encoded = *pages.front();
            for (size_t block = 0; block < count; ++block) {
                const auto* in = encoded.data() + block * packed_bytes;
                float peak, values[width];
                int8_t codes[width];
                std::memcpy(&peak, in, sizeof(peak));
                std::memcpy(codes, in + sizeof(peak), width);
                for (size_t j = 0; j < width; ++j) values[j] = peak * (float(codes[j]) / 127.f);
                std::memcpy(raw.data() + block * block_bytes, values, block_bytes);
            }
            std::copy(encoded.begin() + count * packed_bytes, encoded.end(), raw.begin() + q8_bytes);
        }
    };
    ResidentPrefix prefix;
    std::vector<Plane> planes;
    size_t shared_bytes = 0;
    // Before the first lossy restore, KV rows remain exact and shareable.
    uint32_t exact_rows = 0;
    bool compressed() const {
        return std::any_of(planes.begin(), planes.end(), [](const auto& p) { return p.q8_bytes != 0; });
    }
    template<class Read>
    void append(void* ptr, size_t bytes, size_t row, const SavedPages* parent, Read read, size_t q8_bytes = 0) {
        if (row && q8_bytes) throw std::invalid_argument("INT8 is restricted to GDP state");
        const size_t idx = planes.size();
        auto& dst = planes.emplace_back();
        dst.bytes = bytes;
        size_t off = 0;
        if (row && parent && idx < parent->planes.size()) {
            for (const auto& page : parent->planes[idx].pages) {
                if (page->size() != 1024 * row || off + page->size() > bytes) break;
                dst.pages.push_back(page);
                off += page->size();
            }
        }
        shared_bytes += off;
        // Transfer one span before splitting it into immutable token pages.
        std::vector<uint8_t> data(bytes-off);
        if (!data.empty()) read(data.data(),static_cast<uint8_t*>(ptr)+off,data.size());
        if (q8_bytes) {
            dst.q8_bytes = q8_bytes;
            dst.pack(data);
            return;
        }
        const size_t page = row ? row*1024 : bytes;
        for (size_t i=0;i<data.size();i+=page)
            dst.pages.push_back(std::make_shared<const std::vector<uint8_t>>(data.begin()+i,data.begin()+std::min(data.size(),i+page)));
    }
    template<class Write>
    void restore(size_t idx, void* ptr, size_t bytes, Write write, size_t skip = 0) const {
        const auto& plane = planes.at(idx);
        if (plane.bytes != bytes || skip > bytes || (skip && plane.q8_bytes)) throw std::runtime_error("checkpoint geometry mismatch");
        std::vector<uint8_t> data;
        data.reserve(bytes - skip);
        size_t remaining = skip;
        if (plane.q8_bytes) plane.unpack(data);
        else for (const auto& page : plane.pages) {
            // The immutable GPU archive spans whole 1024-row pages.
            if (remaining) {
                if (remaining < page->size()) throw std::runtime_error("partial archive page");
                remaining -= page->size();
            } else data.insert(data.end(),page->begin(),page->end());
        }
        if (remaining || data.size()!=bytes-skip) throw std::runtime_error("short checkpoint plane");
        if (!data.empty()) write(static_cast<uint8_t*>(ptr)+skip,data.data(),data.size());
    }
};

// One owner-only tmpfs file across engine restarts. Fixed tensor layout
// generated locally, checksum over the complete image, no device pointers.
struct PrefixFile {
    std::string path;
    bool create = false;
    SavedPages root;
    // Explicit, reusable prefix snapshots bind their image to the model and
    // producer. SessionDisk supplies its own tag. Diagnostic fixtures use v1.
    std::string binding;
    using Digest = std::array<unsigned char, SHA256_DIGEST_LENGTH>;
    static bool transfer(int fd, void* p, size_t n, bool writing) {
        auto* b=static_cast<uint8_t*>(p);
        while (n) {
            ssize_t k=writing ? ::write(fd,b,n) : ::read(fd,b,n);
            if (k<0 && errno==EINTR) continue;
            if (k<=0) return false;
            b+=k; n-=size_t(k);
        }
        return true;
    }
    struct File { int fd; ~File(){if(fd>=0) ::close(fd);} };
    // Only the known layout supplied by the engine determines allocation sizes.
    bool image(SavedPages& state, bool save, const std::vector<std::pair<size_t,size_t>>& layout, bool replace=false) {
        if (path.empty() || state.prefix.tokens.empty() || state.compressed()) return false;
        const std::string tmp = path + ".tmp." + std::to_string(getpid());
        File f{::open((save?tmp:path).c_str(), O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK|
                    (save ? O_CREAT|O_EXCL|O_WRONLY : O_RDONLY),0600)};
        if (f.fd<0) return false;
        struct Cleanup { const std::string& path; bool own; ~Cleanup(){if(own) ::unlink(path.c_str());} } cleanup{tmp,save};
        struct stat st{};
        if (::fstat(f.fd,&st) || !S_ISREG(st.st_mode) || st.st_uid!=geteuid() || (st.st_mode&077)) return false;
        std::array<uint64_t,3> header{0x4e414e4f50584601ULL,state.prefix.tokens.size(),layout.size()};
        if (!binding.empty()) ++header[0];
        auto expected=header;
        size_t size=sizeof(header)+state.prefix.tokens.size()*sizeof(int)+sizeof(Digest);
        for (const auto& [bytes,row] : layout) size+=bytes;
        if (!save && uint64_t(st.st_size)!=size) return false;
        if (save && posix_fallocate(f.fd,0,off_t(size))!=0) return false;
        // Hash each page and bind its order, the prefix and geometry in one final digest.
        std::vector<Digest> hashes;
        if (!binding.empty() && !SHA256(reinterpret_cast<const unsigned char*>(binding.data()),
                                       binding.size(),hashes.emplace_back().data())) return false;
        auto io=[&](void* data,size_t n) {
            if (!transfer(f.fd,data,n,save)) return false;
            return SHA256(static_cast<unsigned char*>(data),n,hashes.emplace_back().data())!=nullptr;
        };
        if (!io(header.data(),sizeof(header)) || header!=expected) return false;
        auto tokens=state.prefix.tokens;
        if (!io(tokens.data(),tokens.size()*sizeof(int)) || tokens!=state.prefix.tokens) return false;
        for (size_t i=0;i<layout.size();++i) {
            const auto [bytes,row]=layout[i];
            const size_t stride=row ? row*1024 : bytes;
            if (!save) state.planes.push_back({{},bytes});
            auto& plane=state.planes.at(i);
            if (plane.bytes!=bytes) return false;
            for (size_t off=0,j=0;off<bytes;off+=stride,++j) {
                size_t n=std::min(stride,bytes-off);
                if (save) {
                    const auto& page=*plane.pages.at(j);
                    if (page.size()!=n || !io(const_cast<uint8_t*>(page.data()),n)) return false;
                } else {
                    auto page=std::make_shared<std::vector<uint8_t>>(n);
                    if (!io(page->data(),n)) return false;
                    plane.pages.push_back(std::move(page));
                }
            }
        }
        Digest digest{};
        if (!SHA256(reinterpret_cast<unsigned char*>(hashes.data()),hashes.size()*sizeof(Digest),digest.data())) return false;
        auto actual=digest;
        if (!transfer(f.fd,actual.data(),actual.size(),save) || actual!=digest) return false;
        return !save || (::fsync(f.fd)==0 && (replace ? ::rename(tmp.c_str(),path.c_str()) : ::link(tmp.c_str(),path.c_str()))==0);
    }
};
}
