// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <vector>
#include "ir/replay.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace universal {
namespace {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "IEEE F32 required");
void disk_type(const ValueDesc& v) {
    byte_count(v);
    if (v.dtype == DType::Effect) throw std::invalid_argument("effect tokens are not capture tensors");
}
void options(CompareOptions o) {
    if (!std::isfinite(o.atol) || !std::isfinite(o.rtol) || !std::isfinite(o.norm_rtol) || o.atol < 0 || o.rtol < 0 ||
        o.norm_rtol < 0)
        throw std::invalid_argument("invalid comparison tolerance");
}
uint32_t bits(float f) { uint32_t u; std::memcpy(&u,&f,4); return u; }
} // namespace
CpuTensor load_tensor(const ValueDesc& v, const std::filesystem::path& path) {
    disk_type(v); uint64_t bytes = byte_count(v); std::error_code ec;
    auto size = std::filesystem::file_size(path,ec);
    if (ec || size != bytes) throw std::invalid_argument("missing/wrong-sized dump: " + path.filename().string());
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::invalid_argument("cannot open dump: " + path.filename().string());
    CpuTensor t; t.dtype = v.dtype; t.shape = v.shape;
    if (v.dtype == DType::F32) t.f32.resize(bytes/4); else t.u32.resize(bytes/4);
    for (size_t i = 0; i < bytes/4; ++i) {
        unsigned char b[4]; if (!in.read(reinterpret_cast<char*>(b),4)) throw std::invalid_argument("truncated dump: " + v.debug_name);
        uint32_t u = uint32_t(b[0]) | uint32_t(b[1])<<8 | uint32_t(b[2])<<16 | uint32_t(b[3])<<24;
        if (v.dtype == DType::F32) std::memcpy(&t.f32[i], &u, 4); else t.u32[i] = u;
    }
    if (in.peek() != std::char_traits<char>::eof()) throw std::invalid_argument("trailing dump bytes");
    validate_tensor(v,t); return t;
}
void save_tensor(const ValueDesc& v, const CpuTensor& t, const std::filesystem::path& path) {
    disk_type(v); validate_tensor(v,t); std::ofstream out(path,std::ios::binary);
    if (!out) throw std::invalid_argument("cannot create dump: " + path.filename().string());
    for (size_t i = 0; i < element_count(v.shape); ++i) {
        uint32_t u = v.dtype == DType::F32 ? bits(t.f32[i]) : t.u32[i];
        unsigned char b[4] = {static_cast<unsigned char>(u),static_cast<unsigned char>(u>>8),static_cast<unsigned char>(u>>16),static_cast<unsigned char>(u>>24)};
        out.write(reinterpret_cast<const char*>(b),4);
    }
    out.close(); if (!out) throw std::invalid_argument("cannot finish dump: " + v.debug_name);
}
Comparison compare_tensor(const ValueDesc& v, const CpuTensor& actual, const CpuTensor& expected, CompareOptions o) {
    options(o); validate_tensor(v,actual); validate_tensor(v,expected); Comparison result;
    double squares = 0;
    const size_t n = element_count(v.shape), rows = v.shape.empty() ? 1 : std::max<size_t>(1, v.shape[0]);
    const size_t row_len = rows ? n / rows : n;
    std::vector<double> row_max(o.norm_rtol > 0 && v.dtype == DType::F32 ? rows : 0, 0.0);
    for (size_t i = 0; i < row_max.size()*row_len; ++i)
        row_max[i/row_len] = std::max(row_max[i/row_len], double(std::abs(expected.f32[i])));
    for (size_t i = 0; i < n; ++i) {
        double a = v.dtype == DType::F32 ? double(actual.f32[i]) : double(actual.u32[i]);
        double e = v.dtype == DType::F32 ? double(expected.f32[i]) : double(expected.u32[i]);
        double diff = std::abs(a-e); bool equal;
        if (v.dtype != DType::F32) equal = actual.u32[i] == expected.u32[i];
        else if (o.bit_exact) equal = bits(actual.f32[i]) == bits(expected.f32[i]);
        else equal = diff <= o.atol + o.rtol * std::abs(e) || (!row_max.empty() && diff <= o.norm_rtol * row_max[i/row_len]);
        if (!equal && result.equal) { result.equal = false; result.first_index = i; result.actual = a; result.expected = e; }
        result.max_abs = std::max(result.max_abs,diff);
        result.max_relative = std::max(result.max_relative,diff / std::max(std::abs(e),double(std::numeric_limits<float>::min())));
        squares += diff*diff;
    }
    result.rms = std::sqrt(squares / element_count(v.shape)); return result;
}
ReplayResult replay(const Graph& g, const CpuBindings& bindings, const CpuBindings& golden, CompareOptions o) {
    validate_graph(g); options(o);
    if (!g.states.empty()) throw std::invalid_argument("stateful capture replay is not implemented");
    size_t count = 0; for (const auto& n : g.nodes) count += n.outputs.size();
    if (golden.size() != count) throw std::invalid_argument("missing or extra golden tensors");
    for (const auto& n : g.nodes) for (auto id : n.outputs) {
        auto it = golden.find(id); if (it == golden.end()) throw std::invalid_argument("missing golden: " + g.values[id].debug_name);
        validate_tensor(g.values[id],it->second);
    }
    CpuState state; auto actual = interpret(g,bindings,state); ReplayResult result;
    for (const auto& n : g.nodes) for (auto id : n.outputs) {
        auto c = compare_tensor(g.values[id],actual.at(id),golden.at(id),o); ++result.compared;
        if (!c.equal) {
            result.equal = false; std::ostringstream s;
            s << std::setprecision(9) << "first mismatch: tensor=" << g.values[id].debug_name
              << " node=" << n.id << " layer=" << n.layer << " role=" << n.role
              << " index=" << c.first_index << " actual=" << c.actual << " expected=" << c.expected
              << " max_abs=" << c.max_abs << " max_relative=" << c.max_relative << " rms=" << c.rms;
            result.first_mismatch = s.str(); return result;
        }
    }
    return result;
}
} // namespace universal
