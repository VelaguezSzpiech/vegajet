S='/srv/dev/projects/ds41-iq1m/clrace5/src/'
def sub(f,a,b,n=1):
    t=open(S+f).read(); assert t.count(a)==n,(f,a[:60],t.count(a)); open(S+f,'w').write(t.replace(a,b))
f='ops/kernels/vj_ds41_iq1m_p2p_sync_m6.hip'
sub(f,'#include "ops/kernels/vj_ds41_fused_math.hpp"\n','#include "ops/kernels/vj_ds41_fused_math.hpp"\n#include "ops/kernels/vj_ds41_iq1m_wait_copy.hpp"\n')
sub(f,'extern "C" __global__ __launch_bounds__(256, 6)\nvoid vj_ds41_iq1m_gtt_pub_m6','''// Switch waitcopy: p2p_wait_m6 with one flag and the copy launch behind it. Grid: x = 256, block = 256.
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_iq1m_p2p_wait_copy(const vjwaitcopy::Args a) {
    __shared__ uint32_t word;
    if (blockIdx.x == 0u) vjwaitcopy::run(a, reinterpret_cast<uint32_t __attribute__((address_space(3)))*>(&word), 256u);
}

extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_iq1m_gtt_pub_m6''')
f='ops/kernels/vj_ds41_iq1m_dense_row1.hip'
sub(f,'''extern "C" __global__ __launch_bounds__(320, VJ_ROW1_WAVES) __attribute__((amdgpu_num_vgpr(VJ_ROW1_VGPR)))
void vj_ds41_iq1m_dense_q5k_row1_f32(DenseF32Args a) {
    if (a.abi != kDenseAbiMagic) return;
    __shared__ float part[1024];
''','''__device__ __forceinline__ void dense_q5k_row1(const DenseF32Args& a, float __attribute__((address_space(3)))* part) {
''')
sub(f,'''        *out = (a.add_to_out & 1u) ? (*out + s) : s;
    }
}

// =================================================================================================
// 2. One-row''','''        *out = (a.add_to_out & 1u) ? (*out + s) : s;
    }
}
extern "C" __global__ __launch_bounds__(320, VJ_ROW1_WAVES) __attribute__((amdgpu_num_vgpr(VJ_ROW1_VGPR)))
void vj_ds41_iq1m_dense_q5k_row1_f32(DenseF32Args a) {
    if (a.abi != kDenseAbiMagic) return;
    __shared__ float part[1024];
    dense_q5k_row1(a, reinterpret_cast<float __attribute__((address_space(3)))*>(part));
}
// Switch listwait: the same product (partition mode, one matrix); one more group behind its groups waits for the host's list of the
// routed experts and copies it into card memory, beside the product instead of in a launch of its own.
extern "C" __global__ __launch_bounds__(320, VJ_ROW1_WAVES) __attribute__((amdgpu_num_vgpr(VJ_ROW1_VGPR)))
void vj_ds41_iq1m_dense_q5k_row1_list(DenseF32ListArgs p) {
    if (p.d.abi != kDenseAbiMagic) return;
    __shared__ float part[1024];
    if (blockIdx.x == (p.d.add_to_out >> 8)) vjwaitcopy::run(p.list, reinterpret_cast<uint32_t __attribute__((address_space(3)))*>(part), __builtin_amdgcn_workgroup_size_x());
    else dense_q5k_row1(p.d, reinterpret_cast<float __attribute__((address_space(3)))*>(part));
}

// =================================================================================================
// 2. One-row''')
sub(f,'#include "ops/kernels/vj_ds41_iq1m_q5_header.hpp"\n','#include "ops/kernels/vj_ds41_iq1m_q5_header.hpp"\n#include "ops/kernels/vj_ds41_iq1m_wait_copy.hpp"\n')
