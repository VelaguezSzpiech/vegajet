// Reads and writes at the end of buffers of odd size; bounds.sh compares what the simulator says. MODE picks one mistake.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
__global__ void touch(unsigned* p, unsigned n, unsigned add) { const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] += add; }
__global__ void look(const unsigned* p, unsigned n, unsigned* o) { const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) o[i & 7] = p[i]; }
int main(int, char** v) {
    const int mode = atoi(v[1]); unsigned *a, *o; hipMalloc(&a, 1000 * 4); hipMalloc(&o, 4096); hipMemset(a, 0, 4000); static unsigned h[4096];
    if (mode == 0) touch<<<16, 64>>>(a, 1000, 1); if (mode == 1) touch<<<16, 64>>>(a, 1001, 1); if (mode == 2) look<<<16, 64>>>(a, 1003, o); if (mode == 3) touch<<<17, 64>>>(a, 1025, 1);
    if (mode == 4) hipMemcpy(a, h, 4004, hipMemcpyHostToDevice); if (mode == 5) hipMemcpy(h, a, 4100, hipMemcpyDeviceToHost); hipDeviceSynchronize(); puts("end"); return 0; }
