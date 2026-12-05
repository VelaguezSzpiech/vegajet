// SPDX-License-Identifier: AGPL-3.0-only
// The ggml IQ lookup tables (core/ggml_iq_tables.hpp, MIT, copied verbatim from ggml) seen from vj_vm_math.hpp.
// clang's HIP mode emits namespace-scope constexpr arrays read from device code into device constant memory, so the
// CPU oracle and the gfx906 kernel index one set of tables.
#pragma once
#include "core/ggml_iq_tables.hpp"

namespace vegajet::vmmath {
namespace iqt = vegajet::ggml_tables;
}
