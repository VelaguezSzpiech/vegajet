// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/autopack/materialize.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/quant_repacker.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace vegajet::pack {
// CPU-only sampled oracle for emitted chunks, not a serving authorization. Reads
// first/middle/last rows independently through the source decoder. One row of
// scratch, irrespective of tensor or chunk height; checks every chunk's SHA/guard.
inline uint64_t verify_sub4_rows(const HostBuffer& b, GgufFile& source) {
    if (b.format != "VJ_Q3_DOT8" && b.format != "VJ_Q2_DOT8") return 0;
    const auto require = [](bool ok) {
        if (!ok) throw std::runtime_error("pack-verify: sub4 plane/quality mismatch");
    };
    require(b.row_end > b.row_begin && b.cols && b.cols <= UINT32_MAX && b.cols % 64 == 0);
    const uint64_t rows = b.row_end - b.row_begin;
    const uint32_t bits = b.format == "VJ_Q3_DOT8" ? 3 : 2;
    const uint64_t qs_stride = b.cols / 32 * bits * 4, dm_stride = b.cols / 64 * 4;
    require(b.bits == bits && b.group == 64 && !b.tcc_xor && b.planes.size() == 2);
    const auto& qs = b.planes[0];
    const auto& dm = b.planes[1];
    require(qs.name == "qs" && qs.offset == 0 && qs.row_stride == qs_stride && rows <= (UINT64_MAX - 16) / qs_stride &&
            qs.bytes == rows * qs_stride + 16);
    require(dm.name == "dm" && dm.offset == qs.bytes && dm.row_stride == dm_stride && rows <= UINT64_MAX / dm_stride &&
            dm.bytes == rows * dm_stride && qs.bytes <= b.bytes.size() && dm.bytes == b.bytes.size() - qs.bytes);
    require(b.sha256 == bundle::to_hex(bundle::sha256(b.bytes.data(), b.bytes.size())));
    require(
        std::all_of(b.bytes.begin() + rows * qs_stride, b.bytes.begin() + qs.bytes, [](uint8_t v) { return v == 0; }));
    const auto* tensor = source.tensor(b.tensor);
    require(tensor && tensor->type == b.source_type && tensor->ne[0] == b.cols);
    const auto type = static_cast<quant::DiskQuantType>(b.source_type);
    const auto rb = quant::DecoderRegistry::instance().row_bytes(type, b.cols);
    require(rb && b.source_offset >= tensor->offset && b.source_offset - tensor->offset <= tensor->n_bytes() &&
            rows <= (tensor->n_bytes() - (b.source_offset - tensor->offset)) / rb);
    const auto* data = source.tensor_data(*tensor);
    require(data != nullptr);
    quant::PackedVjSub4 p;
    p.format = bits == 3 ? quant::NativeFormat::VJ_Q3_DOT8 : quant::NativeFormat::VJ_Q2_DOT8;
    p.rows = 1;
    p.cols = uint32_t(b.cols);
    p.group = 64;
    p.qs.resize(qs_stride / 4 + 4);
    p.dm.resize(dm_stride / 4);
    std::vector<float> expected(b.cols), decoded(b.cols);
    uint64_t count = 0, previous = UINT64_MAX;
    for (uint64_t row : {uint64_t(0), rows / 2, rows - 1}) {
        if (row == previous) continue;
        previous = row;
        std::memcpy(p.qs.data(), b.bytes.data() + row * qs_stride, qs_stride);
        std::memcpy(p.dm.data(), b.bytes.data() + dm.offset + row * dm_stride, dm_stride);
        quant::dequantize_vj_sub4(p, decoded.data());
        const auto* src = data + (b.source_offset - tensor->offset) + row * rb;
        struct Release {
            GgufFile& file;
            const uint8_t* ptr;
            uint64_t bytes;
            ~Release() { file.release(ptr, bytes); }
        } release{source, src, rb};
        require(quant::DecoderRegistry::instance().decode_row_f32(type, src, expected.data(), b.cols));
        for (size_t g = 0; g < p.dm.size(); ++g) {
            const double scale = quant::fp16_to_f32(uint16_t(p.dm[g]));
            const double zero = quant::fp16_to_f32(uint16_t(p.dm[g] >> 16));
            require(std::isfinite(scale) && scale > 0 && std::isfinite(zero));
            const double bound = scale * (0.5 + std::abs(zero) / 2048 + 1e-3);
            double squared = 0;
            for (size_t c = g * 64; c < (g + 1) * 64; ++c) {
                const double error = std::abs(double(decoded[c]) - expected[c]);
                require(std::isfinite(error) && error <= bound);
                squared += error * error;
            }
            require(std::sqrt(squared / 64) <= scale * (0.3 + std::abs(zero) / 1024));
        }
        ++count;
    }
    return count;
}
} // namespace vegajet::pack
