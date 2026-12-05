// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/vm_interp.hpp"
namespace vegajet::vminterp {
bool run_op_qwen4exp(Memory& mem, const vm::VjVmOpDesc& op, std::string* why, bool* handled);
}
