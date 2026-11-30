// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <string>
#include <vector>
namespace vegajet::cli {
bool reference_plan_args(const std::vector<std::string>& args);
int run_reference_plan(const std::string& command, const std::vector<std::string>& args);
} // namespace vegajet::cli
