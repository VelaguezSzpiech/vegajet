// SPDX-License-Identifier: AGPL-3.0-only
// One settled pair per sample. No sysfs, no GPU I/O, no sensor retry.
// Build with the C++20 spine guard. Only the transport lives here.
#include <cstdint>
#include <cstring>
#include <ctime>
#include <cerrno>
#include <initializer_list>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
using U = std::uint64_t;
struct File {
    int fd;
    bool close() noexcept {
        int f=fd;
        fd=-1;
        return f>=0 && ::close(f)==0;
    }
    ~File() { if(fd>=0) ::close(fd); }
};
constexpr const char* scalar="vrmem1";
constexpr const char* devices="vrmem1.devices";
constexpr std::size_t chunk=1025;
constexpr int flags=O_RDONLY|O_NONBLOCK|O_NOFOLLOW|O_CLOEXEC;
constexpr U ns=1'000'000'000ULL;
U stamp(const timespec& t) noexcept {
    return U(t.tv_sec)*ns+U(t.tv_nsec);
}
bool in_time(U start) noexcept {
    timespec t{};
    if(::clock_gettime(CLOCK_MONOTONIC,&t)!=0) return false;
    const U now=stamp(t);
    return start<=now && now-start<=80'000'000;
}
bool trusted(const struct stat& st) noexcept {
    return S_ISREG(st.st_mode) && st.st_uid==0 && !(st.st_mode&0022)
        && st.st_size>0 && st.st_size<off_t(chunk);
}
bool matches(const struct stat& st,const U* expected) noexcept {
    return trusted(st) && st.st_dev==expected[0] && st.st_ino==expected[1] &&
        stamp(st.st_mtim)==expected[2] && stamp(st.st_ctim)==expected[3];
}
bool named(int dir,const char* name,const U* expected) noexcept {
    struct stat st{};
    return ::fstatat(dir,name,&st,AT_SYMLINK_NOFOLLOW)==0 && matches(st,expected);
}
bool clear(int dir,const char* name) noexcept {
    struct stat st{};
    return ::fstatat(dir,name,&st,AT_SYMLINK_NOFOLLOW)==-1 && errno==ENOENT;
}
// The second scan can report a writer before the acquisition starts.
// The caller must take a *new* first snapshot and wait 2 ms again.
int second_scan(int d,const U* expected) noexcept {
    struct stat s{},v{},tmp{};
    if(::fstatat(d,scalar,&s,AT_SYMLINK_NOFOLLOW)!=0 || !trusted(s) ||
       ::fstatat(d,devices,&v,AT_SYMLINK_NOFOLLOW)!=0 || !trusted(v)) return 11;
    bool pending=!matches(s,expected) || !matches(v,expected+4);
    for (auto name : {"vrmem1.devices.tmp","vrmem1.tmp"}) {
        if(::fstatat(d,name,&tmp,AT_SYMLINK_NOFOLLOW)==0) pending=true;
        else if(errno!=ENOENT) return 12;
    }
    return pending ? 10 : 0;
}
bool unchanged(const char* root,const struct stat& parent,int d,const U* v) noexcept {
    struct stat st{};
    return ::lstat(root,&st)==0 && S_ISDIR(st.st_mode) &&
        st.st_ino==parent.st_ino && st.st_dev==parent.st_dev &&
        named(d,scalar,v) && named(d,devices,v+4) &&
        clear(d,"vrmem1.devices.tmp") && clear(d,"vrmem1.tmp");
}
bool read_once(int fd,const U* expected,U start,char* p) noexcept {
    struct stat a{},b{};
    if(::fstat(fd,&a)!=0 || !matches(a,expected) || !in_time(start)) return false;
    const auto n=::read(fd,p,chunk);
    if(n!=a.st_size || ::fstat(fd,&b)!=0 || !matches(b,expected) ||
       b.st_size!=n || ::memchr(p,0,n)) return false;
    p[n]=0;
    return true;
}
} // namespace

// 10 is a pending metadata scan before any source is opened. Every
// other nonzero code, including every acquisition failure, is fatal.
// Do not expose a partial pair. The receiving buffers are disjoint.
extern "C" int hy41_pair(const char* root, const U* expected, U start,
                         char* one, char* both) noexcept {
    if(!root || !expected || !one || !both || !*root || !in_time(start)) return 1;
    File directory{::open(root,O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC|O_PATH)};
    const int d=directory.fd;
    struct stat parent{};
    if(d<0 || ::fstat(d,&parent)!=0 || !S_ISDIR(parent.st_mode)) return 2;
    const int scan=second_scan(d,expected);
    if(scan!=0) return directory.close() && in_time(start) ? scan : 9;
    File a{::openat(d,scalar,flags)};
    if(a.fd<0) return 3;
    File b{::openat(d,devices,flags)};
    if(b.fd<0) return 4;
    if(!unchanged(root,parent,d,expected)) return 5;
    char x[chunk],y[chunk];
    if(!read_once(a.fd,expected,start,x)) return 6;
    if(!read_once(b.fd,expected+4,start,y)) return 7;
    if(!unchanged(root,parent,d,expected)) return 8;
    if(!b.close() || !a.close() || !directory.close() || !in_time(start)) return 9;
    std::memcpy(one,x,std::strlen(x)+1);
    std::memcpy(both,y,std::strlen(y)+1);
    return 0;
}
