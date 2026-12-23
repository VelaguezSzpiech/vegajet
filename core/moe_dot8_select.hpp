// SPDX-License-Identifier: AGPL-3.0-only
// Which routed-expert code object serves a model: the object is chosen from the checkpoint's SwiGLU clamp limit
// (a plain number from the model description), never from a name. Both objects export the same kernel symbols, so exactly
// one of them may be loaded; limit <= 0 keeps the default object untouched.
#pragma once

namespace vegajet::moe_dot8 {

inline constexpr const char* kDefaultObject = "vj_moe_dot8.hsaco";
inline constexpr const char* kClampObject = "vj_moe_dot8_swl10.hsaco";  // built with the limit-10 clamp epilogue
inline constexpr float kClampLimit = 10.0f;                              // the limit the clamp object bakes in

inline const char* object_for(float swiglu_limit) { return swiglu_limit > 0.0f ? kClampObject : kDefaultObject; }
// A positive limit other than the baked-in one cannot be served by the clamp object: the caller must refuse, not guess.
inline bool limit_supported(float swiglu_limit) { return swiglu_limit <= 0.0f || swiglu_limit == kClampLimit; }

// Process-wide selection read by kfd::Device::load_hsaco_dir (set once before the device loads its objects).
// Header-only (one inline variable) so the standalone kfd library, which compiles kfd_runtime.cpp on its own, needs no extra object.
inline float& limit_storage() { static float v = 0.0f; return v; }
inline void set_swiglu_limit(float swiglu_limit) { limit_storage() = swiglu_limit; }
inline float swiglu_limit() { return limit_storage(); }

}  // namespace vegajet::moe_dot8
