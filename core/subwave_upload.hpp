// SPDX-License-Identifier: AGPL-3.0-only
// Upload-time planar -> row-interleaved repack for the sub-wave GEMV family (core/vj_subwave_planar_repack.hpp).
// Opt-in: VEGAJET_SUBWAVE_PLANAR=1. A pure layout transform of an already-built native image (no arithmetic), applied to the
// bytes right before the H2D copy; with the variable unset the engine uploads exactly what it did before.
#pragma once

#include "core/quant_repacker.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::subwave {

bool enabled();

// `img` is plane 0 (codes) immediately followed by plane 1 (metadata) at `plane1_off`, as WeightStreamer builds them.
// `cols` is the tensor's column count (whole row, c0 = 0). Q3 is only repacked for group-64 metadata.
// On success `out` holds rows * row_bytes(fmt, cols) bytes (a row = its codes then its own metadata, guard words dropped).
// False (with *why) when the format / geometry is not served; the caller then uploads `img` unchanged.
bool planar_to_row_interleaved(quant::NativeFormat fmt, const std::vector<uint8_t>& img, uint64_t plane1_off, uint64_t cols,
                               std::vector<uint8_t>* out, uint32_t* rows_out, std::string* why);

// The same transform for a bank of `experts` concatenated per-expert planar images (WeightStreamer::image_experts
// layout: all experts' code planes then all experts' metadata), each holding `slice_rows` rows of `cols` columns.
bool planar_bank_to_row_interleaved(quant::NativeFormat fmt, const std::vector<uint8_t>& img, uint64_t plane1_off,
                                    uint64_t cols, uint64_t experts, uint64_t slice_rows, std::vector<uint8_t>* out,
                                    std::string* why);

}  // namespace vegajet::subwave
