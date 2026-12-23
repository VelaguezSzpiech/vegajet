// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cmath>
#include "core/sampler.hpp"
#include <cerrno>
#include <cstdlib>
#include <string>
#include <string_view>

namespace vegajet::cli {

struct PackSampling {
    float penalty = 0;
    uint32_t window = sampling::kPresenceWindow;
    bool host_logits = false;

    bool parse(const std::string& flag, const std::string& value) {
        char* end = nullptr;
        errno = 0;
        const double x = std::strtod(value.c_str(), &end);
        if (value.empty() || errno || *end || !std::isfinite(x)) return false;
        if (flag == "--presence-window") {
            if (x != std::floor(x) || x < 1 || x > sampling::kMaxPresenceWindow) return false;
            window = static_cast<uint32_t>(x);
        } else {
            if (x < -2 || x > 2) return false;
            penalty = static_cast<float>(x);
        }
        return true;
    }
    void apply(sampling::SamplerParams& p) const {
        p.presence_penalty = penalty;
        p.presence_window = window;
    }
    static bool head_rescan_on() {
        const char* rescan = std::getenv("VJ_DS41_HEAD_RESCAN");
        return rescan && std::string_view(rescan) == "1";
    }
    bool needs_host_logits() const { return host_logits || (penalty != 0 && !head_rescan_on()); }
    bool allow_presence() const { return host_logits || penalty != 0 || head_rescan_on(); }
};

} // namespace vegajet::cli
