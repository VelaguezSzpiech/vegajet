// SPDX-License-Identifier: AGPL-3.0-only
// Which steps may be recorded while the step before runs (@next, @ahead). A step whose values are read back uses its queue once more after it has ended,
// so nothing may be waiting there: neither such a step itself nor the one behind it is recorded ahead.
#pragma once
namespace vegajet::hy41 {
struct StepUse {
    bool dumped = false, stamped = false, watched = false;      // values at a position; clocks of the launches; anything else that needs the plain way (trace, control, bounds, windows)
    bool logged = false;                                        // the kernels' own clocks are read after the step; the step itself may still go the quick way
    bool plain_way() const { return dumped || stamped || watched; }
    bool read_back() const { return dumped || stamped || logged; }
};
inline bool step_quick(bool ahead, const StepUse& now) { return ahead && !now.plain_way(); }
inline bool record_behind(bool ahead, const StepUse& now, bool next_exists, const StepUse& next) { return next_exists && !now.read_back() && step_quick(ahead, next); }
}  // namespace vegajet::hy41
