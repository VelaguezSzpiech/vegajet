#pragma once
#include <stdint.h>
namespace vjkvcomp {
struct alignas(8) Args {
    uint64_t x, xs, kv, gate, ak, norm, knorm, rope;
    uint64_t pool, sync, status, cmp, ikey;
    uint32_t pos;
    float eps;
};
static_assert(sizeof(Args)==112);
constexpr unsigned groups=60, threads=256;
constexpr unsigned pool_bytes=2048*4, sync_bytes=64+128*4;
constexpr const char* object="vj_ds41_kv_comp_fused.hsaco";
constexpr const char* symbol="vj_ds41_kv_comp_fused";
}
