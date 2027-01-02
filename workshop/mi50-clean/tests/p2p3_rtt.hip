// 3x MI50 pairwise P2P check (2026-11-26): peer access, small-copy round trip, 256 MiB peer copy bandwidth.
// Small-copy RTT includes HIP API + DMA launch overhead; it is a relative pair comparison, not wire latency.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); return 1; } } while (0)

int main() {
    int n = 0; CK(hipGetDeviceCount(&n));
    char bus[3][32];
    for (int i = 0; i < n; ++i) CK(hipDeviceGetPCIBusId(bus[i], 32, i));
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) if (i != j) {
        int ok = 0; CK(hipDeviceCanAccessPeer(&ok, i, j));
        std::printf("[P2P] canAccessPeer %d(%s)->%d(%s) = %d\n", i, bus[i], j, bus[j], ok);
        if (!ok) return 2;
        CK(hipSetDevice(i)); CK(hipDeviceEnablePeerAccess(j, 0));
    }
    const size_t big = 256ull << 20;
    void *b[3], *s[3];
    for (int i = 0; i < n; ++i) { CK(hipSetDevice(i)); CK(hipMalloc(&b[i], big)); CK(hipMalloc(&s[i], 256)); CK(hipMemset(b[i], i + 1, big)); }
    CK(hipDeviceSynchronize());
    for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) {
        CK(hipSetDevice(i));
        for (int w = 0; w < 50; ++w) { CK(hipMemcpyPeer(s[j], j, s[i], i, 4)); CK(hipMemcpyPeer(s[i], i, s[j], j, 4)); }
        CK(hipDeviceSynchronize());
        const int R = 2000;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < R; ++r) { CK(hipMemcpyPeer(s[j], j, s[i], i, 4)); CK(hipDeviceSynchronize()); CK(hipMemcpyPeer(s[i], i, s[j], j, 4)); CK(hipDeviceSynchronize()); }
        auto t1 = std::chrono::steady_clock::now();
        double rtt_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / R;
        double bw[2];
        for (int d = 0; d < 2; ++d) {
            int src = d ? j : i, dst = d ? i : j;
            CK(hipMemcpyPeer(b[dst], dst, b[src], src, big));
            CK(hipSetDevice(src)); CK(hipDeviceSynchronize()); CK(hipSetDevice(dst)); CK(hipDeviceSynchronize());
            auto a0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 10; ++r) CK(hipMemcpyPeer(b[dst], dst, b[src], src, big));
            CK(hipSetDevice(src)); CK(hipDeviceSynchronize()); CK(hipSetDevice(dst)); CK(hipDeviceSynchronize()); CK(hipSetDevice(i));
            auto a1 = std::chrono::steady_clock::now();
            bw[d] = 10.0 * big / std::chrono::duration<double>(a1 - a0).count() / 1e9;
        }
        unsigned char v = 0; CK(hipMemcpy(&v, b[i], 1, hipMemcpyDeviceToHost));
        std::printf("[P2P] pair %d(%s)<->%d(%s): 4B round trip %.1f us | %d->%d %.2f GB/s | %d->%d %.2f GB/s | data=%u\n",
                    i, bus[i], j, bus[j], rtt_us, i, j, bw[0], j, i, bw[1], v);
    }
    for (int i = 0; i < n; ++i) { CK(hipSetDevice(i)); CK(hipFree(b[i])); CK(hipFree(s[i])); }
    return 0;
}
