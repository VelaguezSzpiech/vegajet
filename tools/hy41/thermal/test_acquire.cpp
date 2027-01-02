// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only modeled syscall schedules. Build together with acquire.cpp and
// -Wl,--wrap=clock_gettime,--wrap=open,--wrap=openat,--wrap=read,--wrap=close,
// --wrap=fstat,--wrap=fstatat,--wrap=lstat (join the flags without whitespace).
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <array>
#ifdef NDEBUG
#error "Run these tests with assertions"
#endif
using U=std::uint64_t;
extern "C" int hy41_pair(const char*,const U*,U,char*,char*) noexcept;

namespace {
constexpr char root[]="offline";
constexpr int d=400,s=401,v=402;
constexpr char scalar[]="126 120\n",dev[]="120 a000000000000003=126\n";
constexpr U key[]{4,401,501,601,4,402,502,602};
int total,at,nread,nopen,nclose,hit;
enum Fault { None,Error,Inode,Mtime,Ctime,Owner,Link,Group,Writable,Oversize,Empty,
             Short,Nul,Late,Before,Present,Missing };
Fault fault;
std::array<bool,3> open_set;
bool inject(Fault f) {
    if(total==at && fault==f) {hit++;return true;}
    return false;
}
int tick() {
    total++;
    if(inject(Error)){errno=EIO;return -1;}
    return 0;
}
int identify(int fd,struct stat* st) {
    std::memset(st,0,sizeof(*st));
    st->st_uid=0;
    st->st_mode=(fd==d ? S_IFDIR|0755 : S_IFREG|0644);
    st->st_dev=4;
    st->st_ino=fd+int(inject(Inode));
    if(fd==d)return 0;
    st->st_mtim.tv_nsec=fd+100+inject(Mtime);
    st->st_ctim.tv_nsec=fd+200+inject(Ctime);
    st->st_size=fd==s ? sizeof(scalar)-1 : sizeof(dev)-1;
    if(inject(Owner))st->st_uid=1000;
    if(inject(Link))st->st_mode=S_IFLNK|0644;
    if(inject(Group))st->st_mode|=0020;
    if(inject(Writable))st->st_mode|=0002;
    if(inject(Oversize))st->st_size=1025;
    if(inject(Empty))st->st_size=0;
    return 0;
}
int opened(int f) {
    assert(!open_set[f-d]);
    open_set[f-d]=true;
    nopen++;
    return f;
}
int count=0;
int trial(int target,Fault how) {
    fault=how;
    at=target;
    total=nread=nopen=nclose=hit=0;
    char a[1025]={'a'},b[1025]={'b'};
    int rc=hy41_pair(root,key,1'000'000'000,a,b);
    assert(nclose==nopen && nread<=2 && nopen<=3 && !open_set[0] && !open_set[1] && !open_set[2]);
    if(hit==0 || how==None) {
        assert(!rc && nread==2 && !std::strcmp(a,scalar) && !std::strcmp(b,dev));
    } else {
        assert(rc && a[0]=='a' && b[0]=='b');
        // A metadata-only retry must not have opened any sensor descriptor.
        if(rc==10)assert(nopen==1 && nread==0 && (how==Present || how==Inode ||
                                       how==Mtime || how==Ctime));
        count++;
    }
    return total;
}
}

extern "C" int __wrap_clock_gettime(clockid_t type,timespec* t) {
    assert(type==CLOCK_MONOTONIC);
    if(tick())return -1;
    *t=timespec{1,80'000'000};
    if(inject(Late))t->tv_nsec++;
    if(inject(Before))*t=timespec{0,999'999'999};
    return 0;
}
extern "C" int __wrap_fstatat(int dir,const char* name,struct stat* st,int flags) {
    assert(open_set[0] && dir==d && flags==AT_SYMLINK_NOFOLLOW);
    if(tick())return -1;
    if(std::strstr(name,".tmp")) {
        if(inject(Present))return 0;
        errno=ENOENT;return -1;
    }
    if(inject(Missing)){errno=ENOENT;return -1;}
    return identify(!std::strcmp(name,"vrmem1")?s:v,st);
}
extern "C" int __wrap_lstat(const char* path,struct stat* st) {
    assert(!std::strcmp(path,root));
    if(tick())return -1;
    return identify(d,st);
}
extern "C" int __wrap_fstat(int fd,struct stat* st) {
    assert(fd>=d && fd<=v && open_set[fd-d]);
    if(tick())return -1;
    return identify(fd,st);
}
extern "C" int __wrap_open(const char* path,int flags,...) {
    assert(!std::strcmp(path,root) && flags==(O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC|O_PATH));
    return tick()?-1:opened(d);
}
extern "C" int __wrap_openat(int dir,const char* path,int flags,...) {
    assert(dir==d && flags==(O_RDONLY|O_NONBLOCK|O_NOFOLLOW|O_CLOEXEC));
    if(tick())return -1;
    return opened(!std::strcmp(path,"vrmem1")?s:v);
}
extern "C" ssize_t __wrap_read(int fd,void* buf,std::size_t n) {
    assert(n==1025 && fd==(nread==0?s:v) && open_set[fd-d]);
    nread++;
    if(tick())return -1;
    auto data=fd==s?scalar:dev;
    auto len=std::strlen(data);
    std::memcpy(buf,data,len);
    if(inject(Nul))static_cast<char*>(buf)[2]=0;
    return len-int(inject(Short));
}
extern "C" int __wrap_close(int fd) {
    assert(fd>=d && fd<=v && open_set[fd-d]);
    open_set[fd-d]=false;
    nclose++;
    return tick();
}
int main() {
    const int steps=trial(0,None);
    for(int k=1;k<=steps;k++)for(int f=Error;f<=Missing;f++)trial(k,Fault(f));
    assert(count>=120);
    std::printf("PASS %d positions %d injected faults, no partial pair, no descriptor leak\n",steps,count);
}
