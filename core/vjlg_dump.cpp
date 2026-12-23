// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vjlg_dump.hpp"

#include <cstring>

namespace vegajet::logitsdump {
namespace {

void put_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
    p[2] = static_cast<uint8_t>(v >> 16);
    p[3] = static_cast<uint8_t>(v >> 24);
}

bool write_header_le(std::FILE* f, uint32_t n_pos, uint32_t v_tot) {
    uint8_t h[16];
    put_u32_le(h + 0, kVjlgMagic);
    put_u32_le(h + 4, kVjlgVersion);
    put_u32_le(h + 8, n_pos);
    put_u32_le(h + 12, v_tot);
    return std::fwrite(h, 1, sizeof h, f) == sizeof h;
}

}  // namespace

VjlgWriter::VjlgWriter(std::string path) : path_(std::move(path)) {}

VjlgWriter::~VjlgWriter() {
    if (fp_) flush(nullptr);
}

void VjlgWriter::close_noerr() {
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
}

bool VjlgWriter::open(std::string* err) {
    if (fp_) return true;
    flushed_ = false;
    fp_ = std::fopen(path_.c_str(), "wb");
    if (!fp_) {
        if (err) *err = "cannot open logits dump " + path_ + " for writing";
        return false;
    }
    if (!write_header_le(fp_, 0u, 0u) || std::fflush(fp_) != 0) {
        if (err) *err = "cannot write VJLG header to " + path_;
        close_noerr();
        return false;
    }
    n_rows_ = 0;
    v_tot_ = 0;
    return true;
}

bool VjlgWriter::add_row(const float* logits, size_t vocab, std::string* err) {
    if (!logits && vocab) {
        if (err) *err = "VJLG dump: null logits row";
        return false;
    }
    if (!vocab || vocab > UINT32_MAX) {
        if (err) *err = "VJLG dump: invalid vocabulary " + std::to_string(vocab);
        return false;
    }
    if (fp_ && !v_tot_) v_tot_ = static_cast<uint32_t>(vocab);
    if (v_tot_ && v_tot_ != vocab) {
        if (err) *err = "VJLG dump: vocabulary mismatch (" + std::to_string(vocab) + " vs " +
                        std::to_string(v_tot_) + ")";
        return false;
    }
    if (!fp_ && !open(err)) return false;
    if (n_rows_ == UINT32_MAX) {
        if (err) *err = "VJLG dump: too many positions";
        return false;
    }
    if (!v_tot_) v_tot_ = static_cast<uint32_t>(vocab);
    std::vector<uint8_t> le(vocab * 4u);
    for (size_t i = 0; i < vocab; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &logits[i], sizeof bits);
        put_u32_le(le.data() + i * 4u, bits);
    }
    if (std::fwrite(le.data(), 1, le.size(), fp_) != le.size()) {
        if (err) *err = "short write to logits dump " + path_;
        return false;
    }
    ++n_rows_;
    return true;
}

bool VjlgWriter::flush(std::string* err) {
    if (!fp_) return true;
    bool ok = true;
    if (std::fseek(fp_, 0, SEEK_SET) != 0 || !write_header_le(fp_, n_rows_, v_tot_) ||
        std::fflush(fp_) != 0 || std::ferror(fp_) != 0) {
        ok = false;
        if (err) *err = "cannot finalize VJLG header in " + path_;
    }
    if (std::fclose(fp_) != 0) {
        ok = false;
        if (err) *err = "cannot close logits dump " + path_;
    }
    fp_ = nullptr;
    flushed_ = true;
    return ok;
}

bool write_vjlg(const std::string& path, const std::vector<std::vector<float>>& rows, std::string* err) {
    VjlgWriter w(path);
    if (!rows.empty() && !w.open(err)) return false;
    for (const auto& r : rows)
        if (!w.add_row(r.data(), r.size(), err)) return false;
    if (rows.empty()) {
        // Still create a valid file header when explicitly asked; eval/kld rejects n_pos == 0.
        if (!w.open(err)) return false;
    }
    return w.flush(err);
}

}  // namespace vegajet::logitsdump
