// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_router_f32.hpp"
#include <limits>
#include <stdexcept>
namespace vegajet::vmrouter {
bool supported(quant::DiskQuantType t) { return t == GgmlType::F32 || t == GgmlType::BF16; }
size_t image_bytes(quant::DiskQuantType t, uint32_t rows, uint32_t cols) {
    if (!supported(t) || !rows || !cols || uint64_t(rows)*cols > std::numeric_limits<size_t>::max()/sizeof(float))
        throw std::invalid_argument("invalid router type or dimensions");
    return size_t(rows)*cols*sizeof(float);
}
std::vector<float> build_image(quant::DiskQuantType t, const uint8_t* src, size_t n, uint32_t rows, uint32_t cols) {
    const size_t out_bytes = image_bytes(t, rows, cols);
    const auto& reg = quant::DecoderRegistry::instance();
    const uint64_t rb = reg.row_bytes(t, cols);
    if (!src || !rb || rb > std::numeric_limits<size_t>::max()/rows || n != size_t(rb)*rows)
        throw std::invalid_argument("invalid router source bytes");
    std::vector<float> out(out_bytes/sizeof(float));
    for (uint32_t r=0; r<rows; ++r)
        if (!reg.decode_row_f32(t, src + size_t(r)*size_t(rb), out.data()+size_t(r)*cols, cols))
            throw std::invalid_argument("router row decode failed");
    return out;
}
}
