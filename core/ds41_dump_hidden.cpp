// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_dump_hidden.hpp"

#include <cstdio>
#include <cstring>

namespace vegajet::dumphidden {

const char kMarker[] = "ds41-dump-hidden/1";

std::string key_for(int layer, int decode_step) {
    return decode_step < 0 ? "h_layer_" + std::to_string(layer)
                           : "h_layer_" + std::to_string(layer) + "_decode" + std::to_string(decode_step);
}

namespace {
uint32_t crc32(const uint8_t* p, size_t n) {
    static uint32_t t[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        init = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = t[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}
void le16(std::vector<uint8_t>& v, uint16_t x) { v.push_back(uint8_t(x)); v.push_back(uint8_t(x >> 8)); }
void le32(std::vector<uint8_t>& v, uint32_t x) { for (int i = 0; i < 4; ++i) v.push_back(uint8_t(x >> (8 * i))); }
}  // namespace

void NpzWriter::add(const std::string& key, const char* descr, const std::vector<uint64_t>& shape, const void* data, size_t bytes) {
    std::string sh = "(";
    for (size_t i = 0; i < shape.size(); ++i) sh += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
    sh += ")";
    std::string h = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': " + sh + ", }";
    while ((10 + h.size() + 1) % 64) h += ' ';
    h += '\n';
    std::vector<uint8_t> b = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, uint8_t(h.size() & 0xFF), uint8_t(h.size() >> 8)};
    b.insert(b.end(), h.begin(), h.end());
    const auto* d = static_cast<const uint8_t*>(data);
    b.insert(b.end(), d, d + bytes);
    names_.push_back(key + ".npy");
    blobs_.push_back(std::move(b));
}
void NpzWriter::add_f32(const std::string& k, const std::vector<uint64_t>& s, const float* d) {
    uint64_t n = 1;
    for (uint64_t x : s) n *= x;
    add(k, "<f4", s, d, n * 4);
}
void NpzWriter::add_i32(const std::string& k, const std::vector<uint64_t>& s, const int32_t* d) {
    uint64_t n = 1;
    for (uint64_t x : s) n *= x;
    add(k, "<i4", s, d, n * 4);
}

bool NpzWriter::write(const std::string& path, std::string* err) const {
    std::vector<uint8_t> out, cd;
    for (size_t i = 0; i < names_.size(); ++i) {
        const auto& b = blobs_[i];
        const uint32_t crc = crc32(b.data(), b.size()), off = uint32_t(out.size());
        if (b.size() >= 0xFFFFFFFFull || out.size() >= 0xFFFFFFFFull) { if (err) *err = "npz member too large for zip32"; return false; }
        le32(out, 0x04034b50); le16(out, 10); le16(out, 0); le16(out, 0); le16(out, 0); le16(out, 0x21);
        le32(out, crc); le32(out, uint32_t(b.size())); le32(out, uint32_t(b.size()));
        le16(out, uint16_t(names_[i].size())); le16(out, 0);
        out.insert(out.end(), names_[i].begin(), names_[i].end());
        out.insert(out.end(), b.begin(), b.end());
        le32(cd, 0x02014b50); le16(cd, 20); le16(cd, 10); le16(cd, 0); le16(cd, 0); le16(cd, 0); le16(cd, 0x21);
        le32(cd, crc); le32(cd, uint32_t(b.size())); le32(cd, uint32_t(b.size()));
        le16(cd, uint16_t(names_[i].size())); le16(cd, 0); le16(cd, 0); le16(cd, 0); le16(cd, 0); le32(cd, 0); le32(cd, off);
        cd.insert(cd.end(), names_[i].begin(), names_[i].end());
    }
    const uint32_t cd_off = uint32_t(out.size());
    out.insert(out.end(), cd.begin(), cd.end());
    le32(out, 0x06054b50); le16(out, 0); le16(out, 0); le16(out, uint16_t(names_.size())); le16(out, uint16_t(names_.size()));
    le32(out, uint32_t(cd.size())); le32(out, cd_off); le16(out, 0);
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { if (err) *err = "cannot open " + path + " for writing"; return false; }
    const bool ok = std::fwrite(out.data(), 1, out.size(), f) == out.size();
    const bool cl = std::fclose(f) == 0;
    if (!ok || !cl) { if (err) *err = "short write to " + path; return false; }
    return true;
}

void Sink::hidden(int layer, int step, const std::vector<uint64_t>& shape, const float* d) { w_.add_f32(key_for(layer, step), shape, d); }
void Sink::tokens(const std::vector<int32_t>& t) { w_.add_i32("tokens", {t.size()}, t.data()); }

}  // namespace vegajet::dumphidden
