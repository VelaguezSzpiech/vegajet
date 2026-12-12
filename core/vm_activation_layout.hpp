// SPDX-License-Identifier: AGPL-3.0-only
// Activation layouts are optional, but when supplied they must cover every op.
#pragma once
#include "core/vm_layer_program.hpp"
#include <cstddef>
#include <cstdint>

namespace vegajet::vmplan {
inline bool activation_layout_malformed(const Launch& l) {
    return !l.activation_layout.empty() && l.activation_layout.size() != l.ops.size();
}

inline ActivationLayout activation_layout_at(const Launch& l, size_t i) {
    if (l.activation_layout.size() != l.ops.size() || i >= l.ops.size()) return ActivationLayout::Unknown;
    switch (l.activation_layout[i]) {
        case ActivationLayout::Shared: return ActivationLayout::Shared;
        case ActivationLayout::SelectedSlot: return ActivationLayout::SelectedSlot;
        default: return ActivationLayout::Unknown;
    }
}
// Preserve the caller's legacy decision if provenance is unknown.
inline bool split_activation(ActivationLayout layout, bool legacy_split) {
    switch (layout) {
        case ActivationLayout::Shared: return false;
        case ActivationLayout::SelectedSlot: return true;
        default: return legacy_split;
    }
}
} // namespace vegajet::vmplan
