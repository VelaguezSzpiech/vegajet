// The part of the HIP library that our probes use, on the same simulated card (one stream, launches in order).
#include <elf.h>
#include <map>
namespace {
struct D3 { uint32_t x, y, z; };
struct Img { uint64_t va; uint8_t* p; uint64_t size; };
struct Fn { Img m; uint64_t kd; std::vector<uint32_t> at, size; uint32_t bytes; };
struct Evt { uint64_t ns; };
auto& stubs = *new std::map<const void*, std::pair<Img, std::string>>;
auto& made = *new std::map<const void*, Fn*>;
uint64_t hip_va = 0x3000000000ull, ka_va = 0;
double hip_us = 0;
thread_local struct { D3 g, b; size_t sh; void* s; } conf;
uint64_t hip_alloc(uint64_t n, uint32_t fl, uint8_t** h = nullptr) {
    std::lock_guard<std::recursive_mutex> l(mu); start();
    n = std::max<uint64_t>(n, 1); const uint64_t asked = n; n = (n + 4095) & ~4095ull;
    // host and card see the same address, so that pointers can be used on both sides
    const int fd = (int)syscall(SYS_memfd_create, "vram", 0); if (fd < 0 || ftruncate(fd, n)) die("memory");
    auto* p = (uint8_t*)real<mmap_t>("mmap")((void*)hip_va, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE | MAP_FIXED_NOREPLACE, fd, 0); if (p == MAP_FAILED) die("memory map", hip_va);
    Bo b{(uint64_t)p, n, fd, p, gpu_ids.empty() ? 0 : gpu_ids[0], fl, true, asked}; hip_va = (hip_va + n + (2ull << 21) - 1) & ~((1ull << 21) - 1); bos.push_back(b);
    char m[80] = {'A'}; uint32_t v32[3] = {b.gpu, (uint32_t)fd, fl}; memcpy(m + 4, v32, 12); uint64_t v64[4] = {b.va, b.size, (uint64_t)b.host, bos.size()}; memcpy(m + 16, v64, 32); memcpy(m + 48, &asked, 8); say(m, 80); if (h) *h = p; return b.va;
}
Img load(const uint8_t* e) {
    if (!memcmp(e, "__CLANG_OFFLOAD_BUNDLE__", 24)) { uint64_t n; memcpy(&n, e + 24, 8); const uint8_t* q = e + 32; const uint8_t* got = nullptr; for (uint64_t i = 0; i < n; ++i) { uint64_t o, s, t; memcpy(&o, q, 8); memcpy(&s, q + 8, 8); memcpy(&t, q + 16, 8); std::string id((const char*)q + 24, t); q += 24 + t; if (id.find("gfx906") != std::string::npos && s) got = e + o; } if (!got) die("no gfx906 code in bundle"); e = got; }
    if (memcmp(e, ELFMAG, 4)) die("code object is no ELF (compressed?)");
    auto* h = (const Elf64_Ehdr*)e; auto* ph = (const Elf64_Phdr*)(e + h->e_phoff); uint64_t top = 0; for (int i = 0; i < h->e_phnum; ++i) if (ph[i].p_type == PT_LOAD) top = std::max(top, ph[i].p_vaddr + ph[i].p_memsz);
    Img m{}; m.size = top; m.va = hip_alloc(top, KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE, &m.p); for (int i = 0; i < h->e_phnum; ++i) if (ph[i].p_type == PT_LOAD) memcpy(m.p + ph[i].p_vaddr, e + ph[i].p_offset, ph[i].p_filesz); return m;
}
Fn* function(Img m, const char* name) {                                     // the parent knows the arguments from the metadata
    std::lock_guard<std::recursive_mutex> l(mu); char q[80] = {'Q'}; memcpy(q + 16, &m.va, 8); snprintf(q + 24, 8, "%u", (unsigned)strlen(name)); say(q, 80); say(name, strlen(name));
    int64_t r[2]; if (read(talk, r, 16) != 16) die("listener gone"); if (r[0] < 0) return nullptr;
    auto* f = new Fn{m, m.va + r[0], {}, {}, 0}; for (int64_t i = 0; i < r[1]; ++i) { uint32_t a[2]; if (read(talk, a, 8) != 8) die("listener gone"); f->at.push_back(a[0]); f->size.push_back(a[1]); f->bytes = std::max(f->bytes, a[0] + a[1]); } return f;
}
int hip_launch(Fn* f, D3 items, D3 b, size_t sh, void** args, void** extra) {
    std::lock_guard<std::recursive_mutex> l(mu); static uint8_t* kh; if (!ka_va) ka_va = hip_alloc(1 << 16, KFD_IOC_ALLOC_MEM_FLAGS_GTT, &kh); memset(kh, 0, 1 << 12);
    if (args) for (size_t i = 0; i < f->at.size(); ++i) memcpy(kh + f->at[i], args[i], f->size[i]);
    else if (extra) { void* p = nullptr; size_t n = 0; for (void** e = extra; *e && (uintptr_t)*e != 3; e += 2) { if ((uintptr_t)*e == 1) p = e[1]; else if ((uintptr_t)*e == 2) n = *(size_t*)e[1]; } if (p) memcpy(kh, p, n); }
    struct { char k; uint8_t pad[3]; uint32_t gpu, queue, pad2; uint8_t pkt[64]; } m{}; m.k = 'D'; m.gpu = gpu_ids.empty() ? 0 : gpu_ids[0]; uint16_t w[6] = {2, 3, (uint16_t)b.x, (uint16_t)b.y, (uint16_t)b.z, 0}; memcpy(m.pkt, w, 12); uint32_t g[5] = {items.x, items.y, items.z, 0, (uint32_t)sh}; memcpy(m.pkt + 12, g, 20); memcpy(m.pkt + 32, &f->kd, 8); memcpy(m.pkt + 40, &ka_va, 8);
    say(&m, sizeof m); double us; if (read(talk, &us, 8) != 8) die("listener gone"); hip_us = std::max(hip_us, vt.load() / 1000.) + us + (us > 0 ? 1.2 : 0); return 0;   // HIP flushes to the host after every launch: 2.47 instead of 1.27 us
}
void hip_sync() { uint64_t v = vt.load(); const uint64_t e = uint64_t(hip_us * 1000); while (v < e && !vt.compare_exchange_weak(v, e)) {} }
void changed() { char m[80] = {'C'}; say(m, 80); }
} // namespace
extern "C" {
int hipInit(unsigned) { std::lock_guard<std::recursive_mutex> l(mu); start(); return 0; }
int hipGetDeviceCount(int* n) { *n = 1; return 0; } int hipSetDevice(int) { return hipInit(0); } int hipGetDevice(int* d) { *d = 0; return 0; } int hipGetLastError() { return 0; } int hipDeviceSynchronize() { hip_sync(); return 0; } int hipDeviceReset() { return 0; }
int hipDeviceGetName(char* s, int n, int) { snprintf(s, n, "simulated MI50"); return 0; }
int hipDeviceGet(int* d, int) { *d = 0; return 0; } int hipGetDevicePropertiesR0600(void* p, int) { strcpy((char*)p, "simulated MI50"); return 0; }
const char* hipGetErrorString(int e) { return e ? "error on the simulated card" : "no error"; }
int hipMalloc(void** p, size_t n) { *p = (void*)hip_alloc(n, KFD_IOC_ALLOC_MEM_FLAGS_VRAM); return 0; }
int hipHostMalloc(void** p, size_t n, unsigned) { *p = (void*)hip_alloc(n, KFD_IOC_ALLOC_MEM_FLAGS_GTT); return 0; }
int hipFree(void*) { return 0; } int hipHostFree(void*) { return 0; }
// a copy that leaves its allocation altogether stops the program: the real one would fault or fail
static void whole(const void* p, size_t n, bool w) { std::lock_guard<std::recursive_mutex> l(mu); const uint64_t a = (uint64_t)p; for (auto& b : bos) if (b.live && a >= b.va && a < b.va + b.size && a + n > b.va + b.size) die(w ? "copy writes past the end of its allocation" : "copy reads past the end of its allocation", b.va + b.size); fits(a, n, w); }
int hipMemcpy(void* d, const void* s, size_t n, int) { hip_sync(); settle(); whole(s, n, false); whole(d, n, true); memmove(d, s, n); changed(); return 0; }
int hipMemcpyAsync(void* d, const void* s, size_t n, int, void*) { hip_sync(); settle(); whole(s, n, false); whole(d, n, true); memmove(d, s, n); changed(); return 0; }
int hipMemcpyHtoD(void* d, void* s, size_t n) { return hipMemcpy(d, s, n, 1); } int hipMemcpyDtoH(void* d, void* s, size_t n) { return hipMemcpy(d, s, n, 2); }
int hipMemset(void* d, int v, size_t n) { hip_sync(); settle(); whole(d, n, true); if (v) memset(d, v, n); else { memset(d, 0, n); } changed(); return 0; }
int hipMemsetAsync(void* d, int v, size_t n, void*) { return hipMemset(d, v, n); }
int hipModuleLoadData(void** m, const void* e) { *m = new Img(load((const uint8_t*)e)); return 0; }
int hipModuleLoad(void** m, const char* f) { FILE* h = fopen(f, "rb"); if (!h) return 301; std::vector<uint8_t> b; uint8_t t[65536]; size_t n; while ((n = fread(t, 1, sizeof t, h)) > 0) b.insert(b.end(), t, t + n); fclose(h); if (b.size() < 64) return 200; return hipModuleLoadData(m, b.data()); }
int hipModuleUnload(void*) { return 0; }
int hipModuleGetFunction(void** f, void* m, const char* n) { *f = function(*(Img*)m, n); return *f ? 0 : 500; }
int hipModuleLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned sh, void*, void** a, void** e) { return hip_launch((Fn*)f, {gx * bx, gy * by, gz * bz}, {bx, by, bz}, sh, a, e); }
int hipEventCreate(void** e) { *e = new Evt{0}; return 0; } int hipEventCreateWithFlags(void** e, unsigned) { return hipEventCreate(e); } int hipEventDestroy(void*) { return 0; }
int hipEventRecord(void* e, void*) { hip_us = std::max(hip_us, vt.load() / 1000.); ((Evt*)e)->ns = uint64_t(hip_us * 1000); return 0; } int hipEventSynchronize(void*) { hip_sync(); return 0; } int hipEventQuery(void*) { hip_sync(); return 0; }
int hipEventElapsedTime(float* ms, void* a, void* b) { *ms = (((Evt*)b)->ns - ((Evt*)a)->ns) / 1e6f; return 0; }
int hipStreamCreate(void** s) { *s = (void*)1; return 0; } int hipStreamDestroy(void*) { return 0; } int hipStreamSynchronize(void*) { hip_sync(); return 0; }
void** __hipRegisterFatBinary(const void* w) { start(); struct W { uint32_t a, b; const void* p; }; auto* m = new Img(load((const uint8_t*)((const W*)w)->p)); return (void**)m; }
void __hipUnregisterFatBinary(void**) {} void __hipRegisterVar(void**, void*, char*, char*, int, size_t, int, int) {} void __hipRegisterManagedVar(void**, void**, void*, const char*, size_t, unsigned) {}
void __hipRegisterFunction(void** m, const void* h, char*, const char* n, unsigned, void*, void*, void*, void*, int*) { stubs[h] = {*(Img*)m, n}; }
int __hipPushCallConfiguration(D3 g, D3 b, size_t sh, void* s) { conf = {g, b, sh, s}; return 0; }
int __hipPopCallConfiguration(D3* g, D3* b, size_t* sh, void** s) { *g = conf.g; *b = conf.b; *sh = conf.sh; *s = conf.s; return 0; }
int hipLaunchKernel(const void* h, D3 g, D3 b, void** a, size_t sh, void*) { Fn*& f = made[h]; if (!f) { auto it = stubs.find(h); if (it == stubs.end()) return 500; f = function(it->second.first, it->second.second.c_str()); if (!f) return 500; } return hip_launch(f, {g.x * b.x, g.y * b.y, g.z * b.z}, b, sh, a, nullptr); }
}
