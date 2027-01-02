// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hsaco_bundle.hpp"
#include <cerrno>
#include <cstdio>
#include <string_view>

// Concatenated into tools/hy41_q07.hpp after Frame, before Capture. The signed
// six-entry allowlist is generated from the immutable, English-only corpus.
namespace vegajet::hy41::q07 {
inline constexpr char repository[] = "/srv/dev-bulk/datasets/torchspec";
inline constexpr char experiment[] = "hy41-q07-1229-1229";
inline bool job_id(std::string_view s) {
    return s.size()==32 && s.find_first_not_of("0123456789abcdef")==s.npos;
}
inline std::string_view variable(const char* key) {
    const char* value=std::getenv(key);
    return value?value:"";
}
inline bool approved(const std::string& id,const std::vector<uint32_t>& ids,unsigned budget) {
    if (budget!=192 || ids.empty() || ids.size()>320) return false;
    for (const auto& pair:approved_corpus) if (id==pair[0]) {
        std::string request=id+" 192";
        for (auto v:ids) {
            if (v>=kVocab) return false;
            request+=' '; request+=std::to_string(v);
        }
        request+='\n';
        return bundle::to_hex(bundle::sha256(reinterpret_cast<const uint8_t*>(request.data()),
                                             request.size()))==pair[1];
    }
    return false;
}
struct Descriptor {
    int fd;
    explicit Descriptor(int n):fd(n) { require(fd>=0); }
    Descriptor(const Descriptor&)=delete;
    Descriptor& operator=(const Descriptor&)=delete;
    ~Descriptor() { if (fd>=0) ::close(fd); }
    void close_checked() {
        const int n=fd; fd=-1;
        require(!::close(n));
    }
    void private_dir() const {
        struct stat st{};
        require(!::fstat(fd,&st) && S_ISDIR(st.st_mode) && st.st_uid==::geteuid() &&
                (st.st_mode&07777)==0700);
    }
};
constexpr int directory_flags=O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC;
inline std::string publish(int root,const std::string& lease,const uint32_t (&header)[6],
                           const std::vector<Frame>& rows) {
    // No request-controlled path. Refuse existing job dirs, including any
    // incomplete previous attempt. Keep the partial file if anything fails.
    require(job_id(lease));
    if (::mkdirat(root,experiment,0700)) require(errno==EEXIST);
    Descriptor run(::openat(root,experiment,directory_flags));
    run.private_dir();
    require(!::mkdirat(run.fd,lease.c_str(),0700));
    Descriptor job(::openat(run.fd,lease.c_str(),directory_flags));
    job.private_dir();
    Descriptor fd(::openat(job.fd,"rows.partial",
                            O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600));
    bundle::Sha256 hash;
    const auto put=[&](const void* first,size_t n) {
        auto p=static_cast<const uint8_t*>(first);
        hash.update(p,n);
        while (n) {
            const ssize_t sent=::write(fd.fd,p,n);
            if (sent<0 && errno==EINTR) continue;
            require(sent>0);
            p+=sent; n-=size_t(sent);
        }
    };
    put(header,sizeof header);
    put(rows.data(),rows.size()*sizeof(Frame));
    struct stat status{};
    require(!::fstat(fd.fd,&status) && S_ISREG(status.st_mode) && status.st_nlink==1 &&
            status.st_uid==::geteuid() &&
            status.st_size==off_t(sizeof header+rows.size()*sizeof(Frame)) &&
            !::fchmod(fd.fd,0400) && !::fsync(fd.fd));
    fd.close_checked();
    require(!::linkat(job.fd,"rows.partial",job.fd,"rows.hq07",0) &&
            !::unlinkat(job.fd,"rows.partial",0) && !::fsync(job.fd) &&
            !::fsync(run.fd) && !::fsync(root));
    return bundle::to_hex(hash.finish());
}
} // namespace vegajet::hy41::q07
