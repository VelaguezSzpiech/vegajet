// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// gfx906 tbuffer_load_format applies DST_SEL even with format in the
// instruction. The low twelve bits must route XYZW, not constant zeros.
namespace vegajet::ds41_iq1m_abi {
inline constexpr unsigned kTritDescriptor = 0x27facu;
static_assert((kTritDescriptor & 4095u) == (4u | (5u<<3) | (6u<<6) | (7u<<9)));
}
