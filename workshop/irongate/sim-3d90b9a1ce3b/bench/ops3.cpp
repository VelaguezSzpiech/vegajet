// What single memory instructions of one gfx906 compute unit cost, alone and mixed. All addresses are fixed, so the simulator can run the same program.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
typedef unsigned U2 __attribute__((ext_vector_type(2))); typedef unsigned U4 __attribute__((ext_vector_type(4)));
constexpr int N = 150;
#define H(t) (((t) * 2654435761u) >> 7)
#define R4(I) I("%0") I("%1") I("%2") I("%3")
#define OUTS "=&v"(r0), "=&v"(r1), "=&v"(r2), "=&v"(r3)
#define LW "s_waitcnt lgkmcnt(0)\n"
#define VW "s_waitcnt vmcnt(0)\n"
// local memory: ADDR gives the byte address of lane t
#define L(name, T, ADDR, BODY) __global__ __launch_bounds__(256) void name(float* o, const char* g, unsigned mask, unsigned s) { __shared__ uint4 l4[512]; unsigned* l = (unsigned*)l4; unsigned t = threadIdx.x; \
  for (int i = 0; i < 8; ++i) l[t * 8 + i] = t + i; __syncthreads(); unsigned a = ADDR; unsigned f = t; T r0, r1, r2, r3; \
  for (int i = 0; i < N; ++i) asm volatile(R4(BODY) R4(BODY) LW : OUTS : "v"(a), "v"(f)); asm volatile("" :: "v"(r0), "v"(r1), "v"(r2), "v"(r3)); if (s == 77u) o[t] = float(l[a >> 2]); }
#define RD1(d) "ds_read_b32 " d ", %4\n"
#define RD2(d) "ds_read_b64 " d ", %4\n"
#define RP(d) "ds_read2_b32 " d ", %4 offset1:1\n"
#define RPS(d) "ds_read2st64_b32 " d ", %4 offset1:4\n"
#define RPF(d) "ds_read2_b32 " d ", %4 offset1:37\n"
#define RU1(d) "ds_read_u8 " d ", %4\n"
#define SW(d) "ds_swizzle_b32 " d ", %4 offset:swizzle(QUAD_PERM,1,0,3,2)\n"
#define MIX8(d) "ds_read_b32 " d ", %4\n v_fma_f32 %5, %5, %5, %5\n v_fma_f32 %5, %5, %5, %5\n v_fma_f32 %5, %5, %5, %5\n v_fma_f32 %5, %5, %5, %5\n"
L(b64_rand8k, U2, (H(t) & 1023u) * 8u, RD2) L(b64_rand4k, U2, (H(t) & 511u) * 8u, RD2) L(b64_rand1k, U2, (H(t) & 127u) * 8u, RD2) L(b32_rand1k, unsigned, (H(t) & 255u) * 4u, RD1) L(b32_rand4k, unsigned, (H(t) & 1023u) * 4u, RD1)
L(b64_half, U2, (H(t) & 1023u) * 4u, RD2) L(r2_rand4k, U2, (H(t) & 1023u) * 4u, RP) L(r2st_rand4k, U2, (H(t) & 1023u) * 4u, RPS) L(r2far_rand4k, U2, (H(t) & 1023u) * 4u, RPF) L(u8_rand256, unsigned, H(t) & 255u, RU1) L(u8_rand4k, unsigned, H(t) & 4095u, RU1) L(swiz, unsigned, t * 4u, SW)
#define LX(name, ADDR) __global__ __launch_bounds__(256) void name(float* o, const char* g, unsigned mask, unsigned s) { __shared__ uint4 l4[512]; unsigned* l = (unsigned*)l4; unsigned t = threadIdx.x; \
  for (int i = 0; i < 8; ++i) l[t * 8 + i] = t + i; __syncthreads(); unsigned a = ADDR; float f = t; unsigned r0, r1, r2, r3; \
  for (int i = 0; i < N; ++i) asm volatile(R4(MIX8) R4(MIX8) LW : OUTS, "+v"(f) : "v"(a)); if (s == 77u) o[t] = f + r0; }
#undef MIX8
#define MIX8(d) "ds_read_b32 " d ", %5\n v_fma_f32 %4, %4, %4, %4\n v_mul_f32 %4, %4, %4\n v_fma_f32 %4, %4, %4, %4\n v_mul_f32 %4, %4, %4\n"
LX(mix_lds_alu, (H(t) & 2047u) * 4u)
// card memory: every run moves on by STEP bytes and wraps at mask
#define G(name, T, LANE, STEP, BODY, CNT) __global__ __launch_bounds__(256) void name(float* o, const char* g, unsigned mask, unsigned s) { unsigned t = threadIdx.x, w = t >> 6, u = blockIdx.x * 4u + w, k = t & 63u; float f = t; T r0, r1, r2, r3; \
  const unsigned base = __builtin_amdgcn_readfirstlane(u); unsigned at = base * (STEP) * 4u, lane = LANE; \
  for (int i = 0; i < N; ++i) { const char* p[4]; for (int q = 0; q < 4; ++q) p[q] = g + (((at + q * (STEP)) & mask)); at += 4u * (STEP) * (CNT); \
    asm volatile(BODY("%0", "%6") BODY("%1", "%7") BODY("%2", "%8") BODY("%3", "%9") VW : OUTS, "+v"(f) : "v"(lane), "s"(p[0]), "s"(p[1]), "s"(p[2]), "s"(p[3])); } if (s == 77u) o[t] = f + *(float*)&r0; }
#define G1(d, b) "global_load_dword " d ", %5, " b "\n"
#define G4(d, b) "global_load_dwordx4 " d ", %5, " b "\n"
#define G2(d, b) "global_load_dwordx2 " d ", %5, " b "\n"
#define GU(d, b) "global_load_ubyte " d ", %5, " b "\n"
#define GH(d, b) "global_load_ushort " d ", %5, " b "\n"
#define G4F(d, b) "global_load_dwordx4 " d ", %5, " b "\n v_fma_f32 %4, %4, %4, %4\n v_fma_f32 %4, %4, %4, %4\n v_fma_f32 %4, %4, %4, %4\n v_fma_f32 %4, %4, %4, %4\n v_fma_f32 %4, %4, %4, %4\n v_fma_f32 %4, %4, %4, %4\n v_fma_f32 %4, %4, %4, %4\n v_fma_f32 %4, %4, %4, %4\n"
G(g4_seq, U4, k * 16u, 1024u, G4, 1u) G(g2_seq, U2, k * 8u, 512u, G2, 1u) G(g1_seq, unsigned, k * 4u, 256u, G1, 1u) G(gu_seq, unsigned, k, 64u, GU, 1u) G(gh_seq, unsigned, k * 2u, 128u, GH, 1u)
G(g1_lines, unsigned, k * 64u, 4096u, G1, 1u) G(g4_lines, U4, k * 64u, 4096u, G4, 1u) G(g4_seq_alu, U4, k * 16u, 1024u, G4F, 1u) G(g4_stream, U4, k * 16u, 1024u, G4, 360u) G(g4_stream_alu, U4, k * 16u, 1024u, G4F, 360u) G(g1_rand, unsigned, (H(k) & 255u) * 4u, 1024u, G1, 1u)
// latency: one wave per unit, every read needs the one before
__global__ __launch_bounds__(64) void lat_vmem(float* o, const char* g, unsigned mask, unsigned s) { unsigned a = blockIdx.x * 1048576u & mask; for (int i = 0; i < 400; ++i) { unsigned r; asm volatile("global_load_dword %0, %1, %2\n" VW : "=&v"(r) : "v"(a), "s"(g)); a = (a + 4160u + (r & 0u)) & mask; } if (s == 77u) o[threadIdx.x] = a; }
__global__ __launch_bounds__(64) void lat_smem(float* o, const char* g, unsigned mask, unsigned s) { unsigned a = blockIdx.x * 1048576u & mask; for (int i = 0; i < 400; ++i) { unsigned r; asm volatile("s_load_dword %0, %1, %2\n" LW : "=&s"(r) : "s"(g), "s"(a)); a = (a + 4160u + (r & 0u)) & mask; } if (s == 77u) o[threadIdx.x] = a; }
__global__ __launch_bounds__(64) void lat_lds(float* o, const char* g, unsigned mask, unsigned s) { __shared__ unsigned l[64]; l[threadIdx.x] = 0; __syncthreads(); unsigned a = threadIdx.x * 4u; for (int i = 0; i < 400; ++i) { unsigned r; asm volatile("ds_read_b32 %0, %1\n" LW : "=&v"(r) : "v"(a)); a += r; } if (s == 77u) o[threadIdx.x] = a; }
__global__ __launch_bounds__(64) void salu_dep(float* o, const char* g, unsigned mask, unsigned s) { unsigned a = threadIdx.x; float f = a; for (int i = 0; i < 400; ++i) asm volatile("v_readfirstlane_b32 s20, %0\n s_add_u32 s20, s20, 1\n v_mov_b32 %1, s20\n v_mul_f32 %1, %1, %1\n v_readfirstlane_b32 s21, %1\n s_add_u32 s21, s21, 1\n v_mov_b32 %1, s21\n" : "+v"(a), "+v"(f) :: "s20", "s21", "scc"); if (s == 77u) o[threadIdx.x] = f; }
#define RD4(d) "ds_read_b128 " d ", %4\n"
#define WR1(d) "ds_write_b32 %4, %5\n"
#define WR2(d) "ds_write_b64 %4, %5\n"
#define WRP(d) "ds_write2_b32 %4, %5, %5 offset1:1\n"
// one wave per unit walks 4096 lines; a small reach comes round again within the launch
__global__ __launch_bounds__(64) void walk(float* o, const char* g, unsigned mask, unsigned s) { unsigned a = blockIdx.x * 1048576u & mask; for (int i = 0; i < 4096; ++i) { unsigned r; asm volatile("global_load_dword %0, %1, %2\n" VW : "=&v"(r) : "v"(a), "s"(g)); a = (a + 4160u + (r & 0u)) & mask; } if (s == 77u) o[threadIdx.x] = a; }
L(b128_half, U4, (H(t) & 511u) * 8u, RD4) L(b128_rand, U4, (H(t) & 255u) * 16u, RD4) L(w1_rand, unsigned, (H(t) & 1023u) * 4u, WR1) L(w2pair, unsigned, (H(t) & 1023u) * 4u, WRP)
int main() {
    hipDeviceProp_t p; hipGetDeviceProperties(&p, 0); float* o; hipMalloc(&o, 4096); char* g; const size_t big = 512u << 20; if (hipMalloc(&g, big)) return 1; hipMemset(g, 0, big); int bad = 0;
    auto run = [&](const char* n, unsigned mask, auto f, int loc, std::vector<int> gs) { printf("MEASURED %-14s reach %6u KB", n, (mask >> 10) + 1);
        for (int c : gs) { std::vector<double> v; for (int r = 0; r < 7; ++r) { hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b); hipEventRecord(a); f(dim3(c), mask); hipEventRecord(b); hipEventSynchronize(b); float ms; hipEventElapsedTime(&ms, a, b); v.push_back(ms); hipEventDestroy(a); hipEventDestroy(b); } std::sort(v.begin(), v.end()); printf("  %d: %.2f us", c, v[3] * 1e3); bad |= !(v[3] > 0); } printf("\n"); };
#define T(n, m, loc, ...) run(#n, m, [&](dim3 c, unsigned q) { n<<<c, loc>>>(o, g, q, 0u); }, loc, {__VA_ARGS__});
#define TL(n) T(n, 0, 256, 360, 60)
    TL(b128_half) TL(b128_rand) TL(w1_rand) TL(w2pair)
    for (unsigned m : {8191u, 65535u, 262143u, (2u << 20) - 1, (8u << 20) - 1, unsigned(big - 1)}) { T(walk, m, 64, 1, 60) }
    printf(bad ? "FAIL\n" : "ALL PASS\n"); return bad;
}
