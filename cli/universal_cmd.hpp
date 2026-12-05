// SPDX-License-Identifier: AGPL-3.0-only
// `vegajet run --universal` and `vegajet serve --universal`: attach the universal VM engine through the one
// entry both front ends use (universal::open_executor) instead of the per-architecture engine registry.
//
//   vegajet run   --universal -m MODEL.GGUF -p PROMPT [-n N] [--tp N] [--ctx T] [--hsaco-dir DIR]
//   vegajet serve --universal MODEL.GGUF [--tp N] [--ctx T] [--hsaco-dir DIR] [serve common options]
//
// The flag is stripped before dispatch, so the non-universal paths are untouched. Everything below lives in
// cli/universal_cmd.cpp.
#pragma once

#include <string>
#include <vector>

namespace vegajet::cli {

// Returns the process exit code for `cmd` ("run" or "serve") with `args` as left after the CLI-wide options.
// Exit codes: 0 ok, 1 artifact / tokenizer unreadable or refused by the support gate, 2 usage error,
// 3 the VM engine could not attach (CPU-only build, VJ_ALLOW_GPU unset, no GPU) or generation failed.
int run_universal(const std::string& cmd, const std::vector<std::string>& args);

}  // namespace vegajet::cli
