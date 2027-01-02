// Linux/glibc interposer for the pinned DirectFile pread consumer only.
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <openssl/evp.h>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace {
using U = uint64_t;
[[noreturn]] void fail(const char* why) {
    dprintf(2, "OVERLAY FATAL: %s\n", why);
    _exit(97);
}
const char* env(const char* key) {
    const char* v = getenv(key);
    if (!v || !*v) fail(key);
    return v;
}
struct Row {
    U at, end, src;
    std::map<U,U> covered;
};
struct State {
    struct stat base{}, payload{};
    int fd = -1;
    std::mutex mu;
    std::vector<Row> rows;
    U served = 0;
};
State* active;

struct stat info(int fd) {
    struct stat s{};
    if (fstat(fd, &s)) fail("fstat");
    return s;
}
bool same(const struct stat& a, const struct stat& b) {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino;
}
void stable(const struct stat& a, const struct stat& b) {
    if (!same(a,b) || a.st_size != b.st_size || a.st_ctim.tv_sec != b.st_ctim.tv_sec ||
        a.st_ctim.tv_nsec != b.st_ctim.tv_nsec) fail("input changed");
}
bool base_fd(int fd) {
    if (!active || fd < 0) return false;
    auto s = info(fd);
    if (!same(s, active->base)) return false;
    stable(s, active->base);
    return true;
}
void read_all(int fd, void* dst, U n, U at) {
    while (n) {
        ssize_t got = syscall(SYS_pread64, fd, dst, n, at);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) fail("short read");
        dst = static_cast<char*>(dst) + got;
        n -= got;
        at += got;
    }
}
class Hash {
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
public:
    Hash() { if (!ctx || !EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr)) fail("SHA init"); }
    ~Hash() { EVP_MD_CTX_free(ctx); }
    void add(const void* p, size_t n) { if (!EVP_DigestUpdate(ctx,p,n)) fail("SHA update"); }
    void verify(const std::string& expected) {
        unsigned char buf[32];
        if (!EVP_DigestFinal_ex(ctx,buf,nullptr)) fail("SHA final");
        char hex[65];
        for (int i=0; i<32; ++i) snprintf(hex+2*i,3,"%02x",buf[i]);
        if (expected != hex) fail("SHA-256 mismatch");
    }
};
void verify_range(int fd, U at, U n, const std::string& pin, Hash* whole=nullptr) {
    Hash h;
    std::vector<char> buf(1<<20);
    while (n) {
        size_t k = std::min<U>(buf.size(), n);
        read_all(fd,buf.data(),k,at);
        h.add(buf.data(),k);
        if (whole) whole->add(buf.data(),k);
        at += k;
        n -= k;
    }
    h.verify(pin);
}
U number(const std::string& s) {
    U n = 0;
    auto r = std::from_chars(s.data(),s.data()+s.size(),n);
    if (r.ec != std::errc{} || r.ptr != s.data()+s.size() || std::to_string(n) != s) fail("integer");
    return n;
}
void start() {
    State* s = new State;
    int base = open(env("HY41_OVERLAY_BASE"), O_RDONLY|O_CLOEXEC|O_NONBLOCK);
    int dir = open(env("HY41_OVERLAY_DIR"), O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
    if (dir < 0 || base < 0) fail("inputs");
    int table = openat(dir,"overlay.tsv",O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    s->fd = openat(dir,"overlay.bin",O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    close(dir);
    s->base = info(base);
    s->payload = info(s->fd);
    auto ts = info(table);
    if (!S_ISREG(s->base.st_mode) || !S_ISREG(s->payload.st_mode) || !S_ISREG(ts.st_mode) ||
        same(s->base,s->payload) || ts.st_size <= 0 || ts.st_size > 1048576) fail("file type or size");
    std::string text(ts.st_size,'\0');
    read_all(table,text.data(),text.size(),0);
    close(table);
    Hash th, all, geometry;
    th.add(text.data(),text.size());
    th.verify(env("HY41_OVERLAY_TSV_SHA256"));
    std::set<std::string> names;
    U next = 0, prior = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        std::array<std::string,5> f;
        for (int i=0; i<5; ++i) {
            size_t end = text.find_first_of("\t\n",pos);
            if (end == text.npos || end == pos || text[end] != (i==4?'\n':'\t')) fail("table grammar");
            f[i] = text.substr(pos,end-pos);
            pos = end+1;
        }
        U at = number(f[0]), n = number(f[1]), src = number(f[2]);
        if (!names.insert(f[4]).second || f[4].find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789._") != f[4].npos ||
            at < prior || at%32 || !n || n%32 || src != next || src%4096 ||
            at > U(s->base.st_size) || n > U(s->base.st_size)-at ||
            src > U(s->payload.st_size) || n > U(s->payload.st_size)-src) fail("layout");
        const auto line = f[0]+"\t"+f[1]+"\t"+f[2]+"\t"+f[4]+"\n";
        geometry.add(line.data(),line.size());
        verify_range(s->fd,src,n,f[3],&all);
        s->rows.push_back({at,at+n,src,{}});
        prior = at+n;
        next += n;
    }
    if (next != U(s->payload.st_size)) fail("trailing bytes");
    all.verify(env("HY41_OVERLAY_BIN_SHA256"));
#ifdef Q08_SYNTHETIC_ONLY
    if (s->base.st_size > (64<<20)) fail("fixture too large");
    const char* base_pin = env("HY41_FIXTURE_SHA256");
#else
    if (s->rows.size()!=339 || next!=3783942144ULL || s->base.st_size!=72238177280LL) fail("not full Q08");
    // Pin destinations, full lengths, packed offsets and tensor names independently
    // of the content pins. Equal byte totals are not equivalent overlays.
    geometry.verify("1aac3b0ecadfbd8c2e557b5b240fa0177515dcd8d8079288f81baef132f1ce94");
    const char* base_pin = "1f7946114c3d1c31c5fcee4c3c3d2e734ff3a6a1d3b7f3d1f77e110f901a95a3";
#endif
    verify_range(base,0,s->base.st_size,base_pin);
    stable(info(base),s->base);
    stable(info(s->fd),s->payload);
    close(base);
    active = s;
    dprintf(2,"OVERLAY on: %zu tensors, %lu bytes\n",s->rows.size(),next);
}
__attribute__((constructor)) void init() {
    try { start(); } catch (...) { fail("init"); }
}
// Union of half-open byte intervals. Duplicate, overlapping, out-of-order and
// sub-32-byte requests must neither invent coverage nor lose a split block.
void mark(Row& row,U x,U y) {
    std::lock_guard<std::mutex> guard(active->mu);
    auto& m = row.covered;
    auto it = m.lower_bound(x);
    if (it != m.begin() && std::prev(it)->second >= x) --it;
    while (it != m.end() && it->first <= y) {
        x = std::min(x,it->first);
        y = std::max(y,it->second);
        active->served -= it->second-it->first;
        it = m.erase(it);
    }
    m.emplace_hint(it,x,y);
    active->served += y-x;
}
__attribute__((destructor)) void finish() {
    if (!active) return;
    std::lock_guard<std::mutex> guard(active->mu);
    stable(info(active->fd),active->payload);
    U want = active->payload.st_size;
    bool ok = active->served == want;
    dprintf(2,"OVERLAY exact: %lu of %lu bytes, %s\n",active->served,want,ok?"COMPLETE":"INCOMPLETE");
    if (!ok) _exit(97);
}
} // namespace
extern "C" ssize_t pread(int fd,void* buf,size_t n,off_t off) {
    ssize_t got = syscall(SYS_pread64,fd,buf,n,off);
    if (got<=0 || !base_fd(fd)) return got;
    try {
        U a = off, b = a+got;
        auto& rows = active->rows;
        auto it = std::lower_bound(rows.begin(),rows.end(),a,[](const Row& r,U p){return r.end<=p;});
        for (; it!=rows.end() && it->at<b; ++it) {
            U x = std::max(it->at,a), y = std::min(it->end,b);
            read_all(active->fd,static_cast<char*>(buf)+(x-a),y-x,it->src+(x-it->at));
            stable(info(active->fd),active->payload);
            mark(*it,x,y);
        }
    } catch (...) { fail("coverage"); }
    return got;
}
extern "C" ssize_t pread64(int fd,void* b,size_t n,off64_t o) {return pread(fd,b,n,o);}
extern "C" ssize_t __pread_chk(int fd,void* b,size_t n,off_t o,size_t cap) {
    if (n>cap) fail("buffer");
    return pread(fd,b,n,o);
}
extern "C" ssize_t __pread64_chk(int fd,void* b,size_t n,off64_t o,size_t cap) {return __pread_chk(fd,b,n,o,cap);}
extern "C" void* mmap(void* a,size_t n,int prot,int flags,int fd,off_t off) noexcept {
    if (!(flags & MAP_ANONYMOUS) && base_fd(fd)) fail("mmap bypass");
    return reinterpret_cast<void*>(syscall(SYS_mmap,a,n,prot,flags,fd,off));
}
extern "C" void* mmap64(void* a,size_t n,int prot,int flags,int fd,off64_t off) noexcept {return mmap(a,n,prot,flags,fd,off);}
extern "C" FILE* fopen(const char* p,const char* m) {
    static auto real = reinterpret_cast<decltype(&fopen)>(dlsym(RTLD_NEXT,"fopen"));
    if (!real) fail("fopen");
    auto f = real(p,m);
    if (f && base_fd(fileno(f))) fail("stream bypass");
    return f;
}
extern "C" FILE* fopen64(const char* p,const char* m) {return fopen(p,m);}
extern "C" ssize_t read(int fd,void* buf,size_t n) {
    if (base_fd(fd)) fail("read bypass");
    return syscall(SYS_read,fd,buf,n);
}
