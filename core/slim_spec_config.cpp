// SPDX-License-Identifier: AGPL-3.0-only
#include "core/slim_spec_config.hpp"

#include <utility>

namespace vegajet::draft {

const char* slim_spec_source_name(SlimSpecSource s) {
    switch (s) {
    case SlimSpecSource::kNone:
        return "none";
    case SlimSpecSource::kFlag:
        return "flag";
    case SlimSpecSource::kEnv:
        return "env";
    case SlimSpecSource::kFile:
        return "file";
    }
    return "none";
}

namespace {

// First non-empty value wins: the layers are already ordered flag, env, file.
bool pick(const SlimSpecChoice& flag, const SlimSpecChoice& env, const SlimSpecChoice& file,
          std::string SlimSpecChoice::*field, SlimSpecSource& src, std::string& value) {
    const std::pair<const SlimSpecChoice*, SlimSpecSource> order[] = {
        {&flag, SlimSpecSource::kFlag}, {&env, SlimSpecSource::kEnv}, {&file, SlimSpecSource::kFile}};
    for (const auto& layer : order) {
        const std::string& v = (*layer.first).*field;
        if (v.empty()) continue;
        src = layer.second;
        value = v;
        return true;
    }
    src = SlimSpecSource::kNone;
    value.clear();
    return false;
}

} // namespace

bool resolve_slim_spec(const SlimSpecLayers& layers, SlimSpecConfig& out, std::string* error) {
    SlimSpecConfig cfg;
    pick(layers.flag, layers.env, layers.file, &SlimSpecChoice::weights, cfg.weights_source, cfg.weights);
    std::string mode_text;
    const bool mode_given =
        pick(layers.flag, layers.env, layers.file, &SlimSpecChoice::mode, cfg.mode_source, mode_text);
    if (mode_given && !parse_head_mode(mode_text.c_str(), cfg.mode)) {
        if (error) *error = "slimspec mode takes slim|slim_dspark|slim_dloop";
        return false;
    }
    if (cfg.weights.empty()) {
        if (error)
            *error = "slimspec needs a trained head: set --spec-slimspec FILE, VJ_SLIMSPEC_WEIGHTS or the "
                     "spec_slimspec_weights config key";
        return false;
    }
    cfg.enabled = true;
    out = std::move(cfg);
    return true;
}

} // namespace vegajet::draft
