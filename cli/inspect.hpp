// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <string>
#include <vector>

namespace vegajet::gpusel { struct Selection; }
namespace vegajet::cli {
int run_inspect(const std::vector<std::string>& args);
// `bench` and `run` share the planning + code-object validation path.
int run_soak(const std::vector<std::string>& args);
int run_bench(const std::string& cmd, const std::vector<std::string>& args,
              const gpusel::Selection& gpus, const std::string& explicit_spec);
} // namespace vegajet::cli
