// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/lower/model.hpp"
#include "core/quant_unpackers.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace universal::lower {
CpuTensor decode_tensor(const TensorSource& s) {
    auto count = element_count(s.shape);
    byte_count({0,DType::F32,s.shape,Storage::Weight,"source"});
    const auto traits = vegajet::ggml_type_traits(s.type);
    if (!traits.block_elems || s.shape.back() % traits.block_elems ||
        count / traits.block_elems > SIZE_MAX / traits.block_bytes ||
        s.bytes.size() != count / traits.block_elems * traits.block_bytes)
        throw std::invalid_argument("source tensor type/row alignment/byte extent");
    std::vector<float> out(count);
    if (s.type == 39) {
        // OCP E2M1 and E8M0: 255 denotes NaN (reject); 0 denotes 2^-127,
        // NOT zero. ldexp also preserves signed zero and subnormal results.
        static constexpr float levels[16] = {0,.5f,1,1.5f,2,3,4,6,-0.f,-.5f,-1,-1.5f,-2,-3,-4,-6};
        for (size_t block = 0; block < count/32; ++block) {
            const auto* p = s.bytes.data() + block*17;
            if (p[0] == 255) throw std::invalid_argument("MXFP4 reserved E8M0 scale 255");
            for (size_t j = 0; j < 16; ++j) {
                out[block*32+j] = std::ldexp(levels[p[j+1]&15], int(p[0])-127);
                out[block*32+j+16] = std::ldexp(levels[p[j+1]>>4], int(p[0])-127);
            }
        }
    } else if (s.type == 0) {
        // Canonical source transport is little-endian, independent of host.
        for (size_t i = 0; i < count; ++i) {
            uint32_t bits = uint32_t(s.bytes[4*i]) | uint32_t(s.bytes[4*i+1])<<8 |
                            uint32_t(s.bytes[4*i+2])<<16 | uint32_t(s.bytes[4*i+3])<<24;
            std::memcpy(&out[i], &bits, sizeof(bits));
        }
    } else if (!vegajet::quant::unpack_quantized(static_cast<vegajet::GgmlType>(s.type),
                   s.bytes.data(), s.bytes.size(), out.data(), out.size(), count)) {
        throw std::invalid_argument("unsupported source quantization " + std::to_string(s.type));
    }
    auto tensor = CpuTensor::floats(s.shape,std::move(out));
    validate_tensor({0,DType::F32,s.shape,Storage::Weight,"decoded source"},tensor);
    return tensor;
}
} // namespace universal::lower
