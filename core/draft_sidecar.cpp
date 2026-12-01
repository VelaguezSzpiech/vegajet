// SPDX-License-Identifier: AGPL-3.0-only
#include "core/draft_sidecar.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>

namespace vegajet::draft {
namespace {

constexpr char kMagic[8] = {'V', 'J', 'S', 'L', 'I', 'M', 'H', '1'};
constexpr uint64_t kMaxElements = 1ull << 32; // 4 G weights: a typo guard, not a policy

bool digits_only(const std::string& s) {
    if (s.empty() || s.size() > 10) return false;
    for (char c : s)
        if (c < '0' || c > '9') return false;
    return true;
}

uint32_t parse_u32(const std::string& key, const std::string& value) {
    if (!digits_only(value)) throw std::invalid_argument("slim head sidecar: bad " + key);
    const uint64_t v = std::stoull(value);
    if (v == 0 || v > UINT32_MAX) throw std::invalid_argument("slim head sidecar: bad " + key);
    return static_cast<uint32_t>(v);
}

uint64_t payload_elements(const SlimHeadSpec& s) {
    return uint64_t{s.ffn} * s.hidden + uint64_t{s.rank} * s.ffn + uint64_t{s.vocab} * s.rank;
}

} // namespace

bool SlimHeadSpec::valid() const {
    if (hidden == 0 || ffn == 0 || rank == 0 || vocab == 0 || positions == 0) return false;
    if (positions > 64u) return false;
    if (uint64_t{hidden} * ffn > kMaxElements || uint64_t{rank} * ffn > kMaxElements ||
        uint64_t{vocab} * rank > kMaxElements)
        return false;
    if (!vocab_sha256.empty() && vocab_sha256.size() != 64) return false;
    for (char c : vocab_sha256)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

bool SlimHeadSpec::compatible_with(uint32_t target_hidden, uint32_t target_vocab, const std::string& sha) const {
    if (!valid() || hidden != target_hidden || vocab != target_vocab) return false;
    if (vocab_sha256.empty() || sha.empty()) return true;
    return vocab_sha256 == sha;
}

bool Sidecar::valid() const {
    return spec.valid() && w1.size() == uint64_t{spec.ffn} * spec.hidden &&
           w2.size() == uint64_t{spec.rank} * spec.ffn && u.size() == uint64_t{spec.vocab} * spec.rank;
}

uint64_t slim_head_sidecar_bytes(const SlimHeadSpec& s) {
    return s.valid() ? payload_elements(s) * 2 : 0;
}

uint64_t slim_head_full_bytes(const SlimHeadSpec& s) {
    return s.valid() ? uint64_t{s.vocab} * s.hidden * 4 : 0;
}

uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t mag = x & 0x7fffffffu;
    if (mag >= 0x7f800000u) return static_cast<uint16_t>(sign | 0x7c00u | (mag > 0x7f800000u ? 0x200u : 0u));
    if (mag >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u); // rounds past 65504 -> inf
    if (mag < 0x33000000u) return static_cast<uint16_t>(sign);            // < 2^-25 -> zero
    const uint32_t exp = mag >> 23;
    const uint32_t mant = mag & 0x7fffffu;
    if (exp <= 112u) { // result is subnormal: shift the implicit-bit view into the 10-bit field
        const uint32_t shift = 126u - exp;
        const uint32_t v = mant | 0x800000u;
        uint32_t r = v >> shift;
        const uint32_t rem = v & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return static_cast<uint16_t>(sign | r);
    }
    uint32_t e = exp - 112u; // f16 biased exponent
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        if (++m == 0x400u) {
            m = 0;
            if (++e >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<uint16_t>(sign | (e << 10) | m);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (man == 0)
            bits = sign;
        else {
            int e = -1;
            do {
                ++e;
                man <<= 1;
            } while ((man & 0x400u) == 0);
            man &= 0x3ffu;
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

std::vector<uint8_t> serialize_sidecar(const Sidecar& s) {
    if (!s.valid()) throw std::invalid_argument("slim head sidecar: inconsistent geometry or operand sizes");
    std::string header = "version=1\n";
    header += "dtype=f16\n";
    header += "hidden=" + std::to_string(s.spec.hidden) + "\n";
    header += "ffn=" + std::to_string(s.spec.ffn) + "\n";
    header += "rank=" + std::to_string(s.spec.rank) + "\n";
    header += "vocab=" + std::to_string(s.spec.vocab) + "\n";
    header += "positions=" + std::to_string(s.spec.positions) + "\n";
    header += "vocab_sha256=" + s.spec.vocab_sha256 + "\n";
    header += "tensors=w1,w2,u\n";
    std::vector<uint8_t> out;
    out.insert(out.end(), kMagic, kMagic + 8);
    const uint32_t h = static_cast<uint32_t>(header.size());
    for (int i = 0; i < 4; ++i)
        out.push_back(static_cast<uint8_t>((h >> (8 * i)) & 0xffu));
    out.insert(out.end(), header.begin(), header.end());
    for (const std::vector<float>* t : {&s.w1, &s.w2, &s.u})
        for (float f : *t) {
            const uint16_t half = f32_to_f16(f);
            out.push_back(static_cast<uint8_t>(half & 0xffu));
            out.push_back(static_cast<uint8_t>(half >> 8));
        }
    return out;
}

Sidecar parse_sidecar(const std::vector<uint8_t>& bytes) {
    constexpr size_t kPrefix = 12;
    if (bytes.size() < kPrefix + 1) throw std::invalid_argument("slim head sidecar: truncated prefix");
    if (std::memcmp(bytes.data(), kMagic, 8) != 0) throw std::invalid_argument("slim head sidecar: bad magic");
    uint32_t h = 0;
    for (int i = 0; i < 4; ++i)
        h |= static_cast<uint32_t>(bytes[8 + static_cast<size_t>(i)]) << (8 * i);
    if (h == 0 || bytes.size() < kPrefix + h) throw std::invalid_argument("slim head sidecar: truncated header");
    const std::string header(reinterpret_cast<const char*>(bytes.data() + kPrefix), h);
    std::map<std::string, std::string> kv;
    size_t pos = 0;
    while (pos < header.size()) {
        const size_t nl = header.find('\n', pos);
        if (nl == std::string::npos) throw std::invalid_argument("slim head sidecar: unterminated header line");
        const std::string line = header.substr(pos, nl - pos);
        pos = nl + 1;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) throw std::invalid_argument("slim head sidecar: header line without =");
        const std::string key = line.substr(0, eq);
        static const char* kKeys[] = {"version", "dtype",     "hidden",       "ffn",    "rank",
                                      "vocab",   "positions", "vocab_sha256", "tensors"};
        bool known = false;
        for (const char* k : kKeys)
            known = known || key == k;
        if (!known) throw std::invalid_argument("slim head sidecar: unknown header key " + key);
        if (!kv.emplace(key, line.substr(eq + 1)).second)
            throw std::invalid_argument("slim head sidecar: duplicate header key " + key);
    }
    for (const char* k : {"version", "dtype", "hidden", "ffn", "rank", "vocab", "positions", "vocab_sha256", "tensors"})
        if (kv.count(k) == 0) throw std::invalid_argument(std::string("slim head sidecar: missing header key ") + k);
    if (kv["version"] != "1") throw std::invalid_argument("slim head sidecar: unsupported version");
    if (kv["dtype"] != "f16") throw std::invalid_argument("slim head sidecar: dtype must be f16");
    if (kv["tensors"] != "w1,w2,u") throw std::invalid_argument("slim head sidecar: unexpected tensor list");

    Sidecar s;
    s.spec.hidden = parse_u32("hidden", kv["hidden"]);
    s.spec.ffn = parse_u32("ffn", kv["ffn"]);
    s.spec.rank = parse_u32("rank", kv["rank"]);
    s.spec.vocab = parse_u32("vocab", kv["vocab"]);
    s.spec.positions = parse_u32("positions", kv["positions"]);
    s.spec.vocab_sha256 = kv["vocab_sha256"];
    if (!s.spec.valid()) throw std::invalid_argument("slim head sidecar: invalid geometry");

    const uint64_t elements = payload_elements(s.spec);
    const uint64_t want = elements * 2;
    const size_t off = kPrefix + h;
    if (bytes.size() - off != want) throw std::invalid_argument("slim head sidecar: payload length mismatch");
    uint64_t idx = 0;
    auto read_into = [&](std::vector<float>& dst, uint64_t count) {
        dst.resize(count);
        for (uint64_t i = 0; i < count; ++i, idx += 2) {
            const uint16_t half = static_cast<uint16_t>(bytes[off + idx] | (bytes[off + idx + 1] << 8));
            const float f = f16_to_f32(half);
            if (!std::isfinite(f)) throw std::invalid_argument("slim head sidecar: non-finite weight");
            dst[i] = f;
        }
    };
    read_into(s.w1, uint64_t{s.spec.ffn} * s.spec.hidden);
    read_into(s.w2, uint64_t{s.spec.rank} * s.spec.ffn);
    read_into(s.u, uint64_t{s.spec.vocab} * s.spec.rank);
    return s;
}

Sidecar read_sidecar(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::invalid_argument("slim head sidecar: cannot open file");
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) throw std::invalid_argument("slim head sidecar: read failed");
    return parse_sidecar(bytes);
}

void write_sidecar(const std::string& path, const Sidecar& s) {
    const std::vector<uint8_t> bytes = serialize_sidecar(s);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::invalid_argument("slim head sidecar: cannot write file");
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::invalid_argument("slim head sidecar: write failed");
}

} // namespace vegajet::draft
