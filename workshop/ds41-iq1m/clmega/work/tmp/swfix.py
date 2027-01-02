# keeps this branch's numbers, adds the three new switches
import subprocess
p='core/ds41_iq1m_switches.hpp'; s=subprocess.run(['git','show','09066082:'+p],capture_output=True,text=True).stdout
a='    kTaskDirect  = 1u << 21, // routed task tables read from host memory, no copy launch\n'; assert s.count(a)==1
s=s.replace(a,a+'''    kDenseEven   = 1u << 22, // several rows: dense launches in multiples of 60 groups (same waves, same bits)
    kStateRouter = 1u << 23, // vj_ds41_iq1m_state_router: stationary x, publish in the same launch (router, compressor)
    kIndexPar    = 1u << 24, // index weights (32 rows) beside the index query projection; overlaps only with nofence
''')
b='    {"taskdirect", kTaskDirect, "VJ_FLOW_TASK_DIRECT"},'; assert s.count(b)==1
s=s.replace(b,b+' {"even", kDenseEven, "VJ_FLOW_DENSE_BALANCE"},\n    {"routerx", kStateRouter, nullptr},      {"idxpar", kIndexPar, nullptr},'); open(p,'w').write(s)
