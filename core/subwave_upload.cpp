// SPDX-License-Identifier: AGPL-3.0-only
#include "core/subwave_upload.hpp"

#include "core/vj_subwave_planar_repack.hpp"

#include <cstdlib>
#include <cstring>

namespace vegajet::subwave {

bool enabled() {
    const char* e = std::getenv("VEGAJET_SUBWAVE_PLANAR");
    return e && std::strcmp(e, "1") == 0;
}

namespace {
bool q2_geometry(uint64_t cols, uint64_t* cb, uint64_t* mb, uint64_t* guard, std::string* why) {
    if (!cols || cols % 64) { if (why) *why = "planar repack: Q2 needs cols % 64 == 0"; return false; }
    *cb = cols / 32 * 2 * 4;
    *mb = cols / 64 * 4;
    *guard = 16;
    return true;
}
bool q3_geometry(uint64_t cols, uint64_t* cb, uint64_t* mb, uint64_t* guard, std::string* why) {
    if (!cols || cols % 64) { if (why) *why = "planar repack: Q3 needs cols % 64 == 0"; return false; }
    *cb = cols / 32 * 3 * 4;
    *mb = cols / 64 * 4;
    *guard = 16;
    return true;
}
bool q4_geometry(uint64_t cols, uint64_t* cb, uint64_t* mb, uint64_t* guard, std::string* why) {
    if (!cols || cols % 32) { if (why) *why = "planar repack: Q4 needs cols % 32 == 0"; return false; }
    *cb = cols / 2;
    *mb = cols / 32 * 2;
    *guard = 0;
    return true;
}
}  // namespace

bool planar_to_row_interleaved(quant::NativeFormat fmt, const std::vector<uint8_t>& img, uint64_t plane1_off, uint64_t cols,
                               std::vector<uint8_t>* out, uint32_t* rows_out, std::string* why) {
    const auto no = [&](const std::string& m) {
        if (why) *why = "planar repack: " + m;
        return false;
    };
    if (!out) return no("null output");
    uint64_t cb = 0, mb = 0, guard = 0;
    if (fmt == quant::NativeFormat::VJ_Q2_DOT8) {
        if (!q2_geometry(cols, &cb, &mb, &guard, why)) return false;
    } else if (fmt == quant::NativeFormat::VJ_Q3_DOT8) {
        if (!q3_geometry(cols, &cb, &mb, &guard, why)) return false;
    } else if (fmt == quant::NativeFormat::VJ_Q4_DOT8) {
        if (!q4_geometry(cols, &cb, &mb, &guard, why)) return false;
    } else {
        return no("format not served (VJ_Q4_DOT8 / VJ_Q3_DOT8 / VJ_Q2_DOT8 only)");
    }
    const uint64_t qs = plane1_off;
    uint64_t rows = 0;
    bool geom = false;
    if (qs >= guard && (qs - guard) % cb == 0) {
        const uint64_t r = (qs - guard) / cb;
        if (r && img.size() == qs + r * mb) { rows = r; geom = true; }
    }
    if (!geom && qs % cb == 0) {
        const uint64_t r = qs / cb;
        if (r && img.size() == qs + r * mb) { rows = r; geom = true; }
    }
    if (!geom) return no("plane geometry does not match the image size");
    if (rows > UINT32_MAX) return no("empty tensor");
    out->assign(static_cast<size_t>(rows * (cb + mb)), 0);
    for (uint64_t r = 0; r < rows; ++r) {
        std::memcpy(out->data() + r * (cb + mb), img.data() + r * cb, static_cast<size_t>(cb));
        std::memcpy(out->data() + r * (cb + mb) + cb, img.data() + qs + r * mb, static_cast<size_t>(mb));
    }
    if (rows_out) *rows_out = static_cast<uint32_t>(rows);
    return true;
}

bool planar_bank_to_row_interleaved(quant::NativeFormat fmt, const std::vector<uint8_t>& img, uint64_t plane1_off,
                                    uint64_t cols, uint64_t experts, uint64_t slice_rows, std::vector<uint8_t>* out,
                                    std::string* why) {
    const auto no = [&](const std::string& m) {
        if (why) *why = "planar bank repack: " + m;
        return false;
    };
    if (!out || !experts || !slice_rows) return no("empty bank geometry");
    uint64_t cb = 0, mb = 0, guard = 0;
    if (fmt == quant::NativeFormat::VJ_Q2_DOT8) { if (!q2_geometry(cols, &cb, &mb, &guard, why)) return false; }
    else if (fmt == quant::NativeFormat::VJ_Q3_DOT8) { if (!q3_geometry(cols, &cb, &mb, &guard, why)) return false; }
    else if (fmt == quant::NativeFormat::VJ_Q4_DOT8) { if (!q4_geometry(cols, &cb, &mb, &guard, why)) return false; }
    else return no("format not served (VJ_Q4_DOT8 / VJ_Q3_DOT8 / VJ_Q2_DOT8 only)");
    if (plane1_off % experts) return no("plane 0 is not a whole number of expert slabs");
    const uint64_t slab0 = plane1_off / experts;
    const uint64_t need = slice_rows * cb;
    if (slab0 != need && slab0 != need + guard)
        return no("expert slab 0 size does not describe " + std::to_string(slice_rows) + " rows");
    if (img.size() <= plane1_off || (img.size() - plane1_off) % experts)
        return no("plane 1 is not a whole number of expert slabs");
    const uint64_t slab1 = (img.size() - plane1_off) / experts;
    if (slab1 != slice_rows * mb) return no("expert metadata slab size does not describe " + std::to_string(slice_rows) + " rows");
    const uint64_t rb = cb + mb;
    out->assign(static_cast<size_t>(experts * slice_rows * rb), 0);
    for (uint64_t e = 0; e < experts; ++e) {
        const uint8_t* qs = img.data() + e * slab0;
        const uint8_t* dm = img.data() + plane1_off + e * slab1;
        uint8_t* dst = out->data() + e * slice_rows * rb;
        for (uint64_t r = 0; r < slice_rows; ++r) {
            std::memcpy(dst + r * rb, qs + r * cb, static_cast<size_t>(cb));
            std::memcpy(dst + r * rb + cb, dm + r * mb, static_cast<size_t>(mb));
        }
    }
    return true;
}

}  // namespace vegajet::subwave
