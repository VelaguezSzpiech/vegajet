// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/parity.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace universal::parity {
namespace {
std::string hex(const uint8_t* p, size_t n) {
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(digits[p[i] >> 4]);
        out.push_back(digits[p[i] & 15]);
    }
    return out;
}
// FIPS 180-4 SHA-256; this build has no OpenSSL dependency and the rig file can
// be tens of GiB, so the file is hashed in fixed 1 MiB chunks.
class Sha256 {
public:
    void update(const uint8_t* data, size_t n) {
        total_ += n;
        while (n) {
            const auto take = std::min(n, block_.size() - used_);
            std::memcpy(block_.data() + used_, data, take);
            used_ += take; data += take; n -= take;
            if (used_ == block_.size()) { compress(block_.data()); used_ = 0; }
        }
    }
    std::array<uint8_t, 32> finish() {
        const uint64_t bits = total_ * 8;
        // 0x80, zeros to a 56-byte remainder, then the big-endian bit length.
        std::vector<uint8_t> tail(1, 0x80);
        tail.resize((used_ < 56 ? 56 : 120) - used_, 0);
        for (int i = 7; i >= 0; --i) tail.push_back(uint8_t(bits >> (8 * i)));
        total_ = 0; // padding bytes are not message bytes
        size_t off = 0;
        while (off < tail.size()) {
            const auto take = std::min(tail.size() - off, block_.size() - used_);
            std::memcpy(block_.data() + used_, tail.data() + off, take);
            used_ += take; off += take;
            if (used_ == block_.size()) { compress(block_.data()); used_ = 0; }
        }
        std::array<uint8_t, 32> out{};
        for (size_t i = 0; i < 8; ++i)
            for (size_t j = 0; j < 4; ++j) out[i * 4 + j] = uint8_t(h_[i] >> (24 - 8 * j));
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void compress(const uint8_t* b) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(b[4 * i]) << 24) | (uint32_t(b[4 * i + 1]) << 16) | (uint32_t(b[4 * i + 2]) << 8) |
                   uint32_t(b[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const auto s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const auto s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto a = h_[0], bb = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const auto s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const auto ch = (e & f) ^ (~e & g);
            const auto t1 = hh + s1 + ch + k[i] + w[i];
            const auto s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const auto maj = (a & bb) ^ (a & c) ^ (bb & c);
            const auto t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += bb; h_[2] += c; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }
    std::array<uint32_t, 8> h_ = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                  0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<uint8_t, 64> block_{};
    size_t used_ = 0;
    uint64_t total_ = 0;
};
} // namespace

PositionComparison compare_position(const std::vector<float>& reference, const std::vector<float>& actual,
                                    uint32_t row, uint32_t vocab) {
    PositionComparison out;
    if (!vocab) throw std::invalid_argument("compare_position: zero vocabulary");
    if (uint64_t(row) + 1 > reference.size() / vocab || uint64_t(row) + 1 > actual.size() / vocab)
        throw std::invalid_argument("compare_position: row out of range");
    const auto* r = reference.data() + size_t(row) * vocab;
    const auto* a = actual.data() + size_t(row) * vocab;
    double dot = 0, rr = 0, aa = 0, sum = 0, max = 0;
    out.finite = true;
    for (uint32_t i = 0; i < vocab; ++i) {
        if (!std::isfinite(r[i]) || !std::isfinite(a[i])) { out.finite = false; continue; }
        const double d = double(a[i]) - r[i];
        const double abs = std::abs(d);
        if (abs > max) { max = abs; out.worst = i; }
        sum += abs;
        dot += double(r[i]) * a[i];
        rr += double(r[i]) * r[i];
        aa += double(a[i]) * a[i];
    }
    out.max_abs = max;
    out.mean_abs = sum / vocab;
    // A zero-norm row has no direction; it is a failure, never cosine 1.
    out.cosine = (rr > 0 && aa > 0) ? dot / std::sqrt(rr * aa) : 0;
    out.pass = out.finite && rr > 0 && aa > 0 && out.cosine >= kCosineMin; // max_abs: see compare_case
    return out;
}

CaseResult compare_case(const std::string& family, const std::string& layer, const std::string& source,
                        const std::string& target, const std::vector<float>& reference,
                        const std::vector<float>& actual, uint32_t sequence, uint32_t vocab, double cosine_min,
                        double max_abs_limit) {
    if (!(max_abs_limit > 0)) throw std::invalid_argument("compare_case: max_abs limit must be positive");
    if (!(cosine_min >= kCosineMin && cosine_min <= 1))
        throw std::invalid_argument("compare_case: cosine minimum must be within [0.9999, 1]");
    CaseResult c;
    c.family = family; c.layer = layer; c.source = source; c.target = target;
    c.sequence = sequence; c.vocab = vocab;
    if (reference.size() != actual.size() || reference.size() != uint64_t(sequence) * vocab)
        throw std::invalid_argument("compare_case: tensor shape disagrees with [sequence, vocab]");
    if (!sequence) throw std::invalid_argument("compare_case: empty sequence");
    double sum = 0;
    for (uint32_t t = 0; t < sequence; ++t) {
        auto p = compare_position(reference, actual, t, vocab);
        p.pass = p.pass && p.cosine >= cosine_min && p.max_abs <= max_abs_limit;
        c.worst_cosine = std::min(c.worst_cosine, p.cosine);
        c.max_abs = std::max(c.max_abs, p.max_abs);
        sum += p.mean_abs;
        c.positions.push_back(p);
        if (!p.pass && c.reason.empty()) {
            std::ostringstream s;
            s << "position " << t;
            if (!p.finite) s << ": nonfinite logit";
            else if (p.cosine < cosine_min) s << ": cosine " << std::setprecision(9) << p.cosine << " < " << cosine_min;
            else s << ": max_abs " << std::setprecision(9) << p.max_abs << " > " << max_abs_limit;
            c.reason = s.str();
        }
    }
    c.mean_abs = c.positions.size() ? sum / c.positions.size() : 0;
    c.pass = c.reason.empty();
    return c;
}

bool evaluate(Report& report, double cosine_min) {
    report.reason.clear();
    report.pass = true;
    report.cosine_min = cosine_min;
    if (report.cases.empty()) { report.pass = false; report.reason = "no compared cases"; }
    for (const auto& c : report.cases) {
        std::string reason = c.reason;
        for (const auto& p : c.positions)
            if (reason.empty() && (!p.finite || p.cosine < cosine_min))
                reason = p.finite ? "cosine below the requested minimum" : "nonfinite logit";
        if (reason.empty() && !c.pass) reason = "case reported a failure without a position";
        if (c.pass && reason.empty()) continue;
        report.pass = false;
        if (report.reason.empty()) report.reason = c.family + "/" + c.layer + ": " + reason;
    }
    return report.pass;
}

std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (const unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\u000a"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20 || c >= 0x7f) {
                static const char* digits = "0123456789abcdef";
                out += "\\u00"; out.push_back(digits[c >> 4]); out.push_back(digits[c & 15]);
            } else out.push_back(char(c));
        }
    }
    out += '"';
    return out;
}

std::string to_json(const Report& r) {
    std::ostringstream o;
    auto num = [](double x) {
        if (!std::isfinite(x)) return std::string("null");
        std::ostringstream s; s << std::setprecision(17) << x; return s.str();
    };
    o << "{\n  \"schema\": \"vegajet.vj205.parity.v1\",\n";
    o << "  \"job\": " << json_string(r.job) << ",\n";
    o << "  \"model\": " << json_string(r.model) << ",\n";
    o << "  \"model_sha256\": " << json_string(r.model_sha256) << ",\n";
    o << "  \"model_digest\": " << json_string(r.model_digest_tool) << ",\n";
    o << "  \"reference\": " << json_string(r.reference) << ",\n";
    o << "  \"target\": " << json_string(r.target) << ",\n";
    o << "  \"cosine_min_required\": " << num(r.cosine_min) << ",\n";
    // DEC-011: max_abs is reported per position; it gates only when a limit was requested (--max-abs).
    o << "  \"max_abs_limit\": " << (std::isfinite(r.max_abs_limit) ? num(r.max_abs_limit) : std::string("null")) << ",\n";
    o << "  \"pass\": " << (r.pass ? "true" : "false") << ",\n";
    o << "  \"reason\": " << json_string(r.reason) << ",\n";
    o << "  \"cases\": [";
    for (size_t i = 0; i < r.cases.size(); ++i) {
        const auto& c = r.cases[i];
        o << (i ? ",\n" : "\n") << "    {\n";
        o << "      \"family\": " << json_string(c.family) << ",\n";
        o << "      \"layer\": " << json_string(c.layer) << ",\n";
        o << "      \"source\": " << json_string(c.source) << ",\n";
        o << "      \"target\": " << json_string(c.target) << ",\n";
        o << "      \"sequence\": " << c.sequence << ",\n";
        o << "      \"vocab\": " << c.vocab << ",\n";
        o << "      \"pass\": " << (c.pass ? "true" : "false") << ",\n";
        o << "      \"reason\": " << json_string(c.reason) << ",\n";
        o << "      \"worst_cosine\": " << num(c.worst_cosine) << ",\n";
        o << "      \"max_abs\": " << num(c.max_abs) << ",\n";
        o << "      \"mean_abs\": " << num(c.mean_abs) << ",\n";
        o << "      \"positions\": [";
        for (size_t p = 0; p < c.positions.size(); ++p) {
            const auto& x = c.positions[p];
            o << (p ? ",\n" : "\n");
            o << "        {\"position\": " << p << ", \"cosine\": " << num(x.cosine) << ", \"max_abs\": " << num(x.max_abs)
              << ", \"mean_abs\": " << num(x.mean_abs) << ", \"worst_index\": " << x.worst << ", \"finite\": "
              << (x.finite ? "true" : "false") << ", \"pass\": " << (x.pass ? "true" : "false") << "}";
        }
        o << (c.positions.empty() ? "]\n" : "\n      ]\n") << "    }";
    }
    o << (r.cases.empty() ? "]\n}\n" : "\n  ]\n}\n");
    return o.str();
}

std::string sha256_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    Sha256 h;
    std::vector<uint8_t> buffer(1u << 20);
    while (in) {
        in.read(reinterpret_cast<char*>(buffer.data()), std::streamsize(buffer.size()));
        const auto got = in.gcount();
        if (got > 0) h.update(buffer.data(), size_t(got));
    }
    if (in.bad()) return {};
    const auto digest = h.finish();
    return hex(digest.data(), digest.size());
}

std::string external_sha256(const std::string& path, std::string& how) {
    how.clear();
    // Only a fixed command and a path the operator supplied; no shell.
    const std::string quoted = "'" + path + "'";
    if (path.find('\'') != std::string::npos) { how = "path contains a quote"; return {}; }
    const std::string command = "sha256sum -- " + quoted + " 2>/dev/null";
    std::FILE* p = popen(command.c_str(), "r");
    if (!p) { how = "popen failed"; return {}; }
    std::string out;
    char line[4096];
    while (std::fgets(line, sizeof(line), p)) out += line;
    const int status = pclose(p);
    if (status != 0 || out.size() < 64) { how = "sha256sum unavailable"; return {}; }
    for (size_t i = 0; i < 64; ++i)
        if (!std::isxdigit(static_cast<unsigned char>(out[i]))) { how = "malformed sha256sum output"; return {}; }
    how = "sha256sum";
    return out.substr(0, 64);
}

bool write_file(const std::string& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(text.data(), std::streamsize(text.size()));
    out.flush();
    return bool(out);
}
} // namespace universal::parity
