// SPDX-License-Identifier: AGPL-3.0-only
// VJLG v1 binary full-vocabulary logits dump (`vegajet bench --dump-logits FILE` / VEGAJET_LOGITS_DUMP):
//   16-byte little-endian header: u32 magic "VJLG" (0x474C4A56), u32 version 1, u32 n_pos, u32 V_tot
//   followed by n_pos rows of V_tot little-endian float32 logits (one full-vocab row per dumped position).
// eval/kld.py reads this directly (and rejects a bad magic / version / truncated size).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace vegajet::logitsdump {

inline constexpr uint32_t kVjlgMagic = 0x474C4A56u;  // little-endian bytes "VJLG"
inline constexpr uint32_t kVjlgVersion = 1u;
inline constexpr const char* kMarker = "VJLG v1";

class VjlgWriter {
public:
    explicit VjlgWriter(std::string path);
    ~VjlgWriter();
    VjlgWriter(const VjlgWriter&) = delete;
    VjlgWriter& operator=(const VjlgWriter&) = delete;

    // Creates/replaces the output file and writes a placeholder header patched by flush().
    bool open(std::string* err = nullptr);
    // Appends one full-vocabulary row; every row must have the same V_tot.
    bool add_row(const float* logits, size_t vocab, std::string* err = nullptr);
    // Patches n_pos/V_tot into the header, flushes and closes the file. Idempotent.
    bool flush(std::string* err = nullptr);

    bool opened() const { return fp_ != nullptr; }
    size_t rows() const { return n_rows_; }
    uint32_t vocab() const { return v_tot_; }
    const std::string& path() const { return path_; }

private:
    void close_noerr();
    std::string path_;
    std::FILE* fp_ = nullptr;
    uint32_t n_rows_ = 0;
    uint32_t v_tot_ = 0;
    bool flushed_ = false;
};

// Convenience one-shot writer for tests/tools: writes rows verbatim in order.
bool write_vjlg(const std::string& path, const std::vector<std::vector<float>>& rows, std::string* err = nullptr);

}  // namespace vegajet::logitsdump
