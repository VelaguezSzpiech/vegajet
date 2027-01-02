from pathlib import Path
def edit(f, old, new):
 p=Path(f)
 s=p.read_text()
 assert s.count(old)==1,(f,old,s.count(old))
 p.write_text(s.replace(old,new))
h='h/core/hy41_serve.hpp'
edit(h,'#pragma once','#pragma once\n#include "tools/m5n/m5n_heat.hpp"')
edit(h,'    static bool hot(bool pausing) { int m, j; return heat(m, j) && (pausing ? m > 69 || j > 76 : m >= 70 || j >= 79); }','''    // guarded.py stops the installed service at 81 C junction and 72 C HBM.
    static bool hot(bool pausing) {
        static const auto lim = m5n::HeatGuard::policy();
        int m, j;
        if (!heat(m, j)) return std::getenv("HY41_HEAT") != nullptr;
        return pausing ? m > lim.hbm_ok || j > std::min(79., lim.junction_ok)
                       : m >= lim.hbm || j >= std::min(80., lim.junction);
    }''')
d='d/work/core/prefill_w23.hpp'
edit(d,'#pragma once','#pragma once\n#include "tools/m5n/m5n_heat.hpp"')
edit(d,'// VJ_PREFILL_PAUSE_C=76:', '''// The installed DeepSeek service has an independent 82/72 C stop.
// Call only at drained boundaries. A broken sensor keeps the engine paused.
inline vegajet::m5n::HeatGuard::Limits service_limits() {
    auto l = vegajet::m5n::HeatGuard::policy();
    if (l.junction > 81) l.junction = 81;
    if (l.junction_ok > 80) l.junction_ok = 80;
    return l;
}
template<class Stop> inline bool thermal_wait(const Stop& stop) {
    if (!on("VJ_LLM_THERMAL")) return true;
    static vegajet::m5n::HeatGuard guard("/sys/bus/pci/drivers/amdgpu", service_limits());
    while (guard.hot()) {
        if (stop()) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return true;
}
// VJ_PREFILL_PAUSE_C=76:''')
edit(d,'    const int goal = pause_goal();','    if (!thermal_wait(stop)) return 0;\n    const int goal = pause_goal();')
f='d/work/core/vm_engine.cpp'
for loop in ['            while (res.completion_tokens < limit) {', '    for (int32_t i = 0; i < req.max_tokens && !vj_quiesce_requested();) {']:
 edit(f,loop,loop+'\n'+loop[:len(loop)-len(loop.lstrip())]+'    if (!w23::thermal_wait([&] { return vj_quiesce_requested() || cancelled(); })) break;')
