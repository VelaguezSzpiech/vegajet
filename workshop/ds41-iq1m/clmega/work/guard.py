import re,sys,os
kfd="ram_t1_decode ram_session_probe ram_registration_probe ram_iq1m_start iq_tile_probe iq_tile_ops_probe iq_prefill_rollback_probe iq_prefill_probe iq_prefill_index_probe iq_prefill_decode iq_planes_probe iq_m6_verify_probe iq_kv_probe iq_index_probe iq_flow_m6_probe iq_csa_probe ds41_iq1m_q1_table_probe ds41_dspark_chain_kfd_probe vj_holder vj_holder_probe vj_bench_kfd_vs_hip_gap iq_m6_probe".split()
files=["tools/%s.cpp"%k for k in kfd]+["tests/bench_op_moe_iq.cpp"]
hip=[l.strip() for l in os.popen("grep -lE 'hipSetDevice|hipInit' tools/*.cpp tests/*.cpp") if 'dspark_head_probe' not in l and 'kfd_vs_hip' not in l]
for f in files+hip:
    t=open(f).read().split("\n")
    if any("card_permission(" in l for l in t): print("has",f); continue
    m=[k for k,l in enumerate(t) if re.match(r"\s*int main",l)][-1]
    b=os.path.basename(f)[:-4]
    if b=="vj_holder": pat=r"\s*CardMemory m;"
    elif b=="vj_holder_probe": pat=r"\s*std::vector<pid_t> alive"
    elif b=="vj_bench_kfd_vs_hip_gap": pat=r"\s*const std::string dir = argv\[2\]"
    elif b=="iq_m6_probe": pat=r'\s*if \(argc == 3 && std::strcmp\(argv\[1\], "--tp3"\)'
    elif f in hip: pat=r".*\b(hipSetDevice|hipInit|hipGetDeviceCount)\("
    else: pat=r".*(release_refusal_count\(\)|\bDevice dev;)"
    c=[k for k in range(m,len(t)) if re.match(pat,t[k])]
    if not c: print("NONE",f); continue
    k=c[0]; ind=re.match(r"\s*",t[k]).group(0)
    if k==m: print("INLINE",f); continue
    t.insert(k,'%sif (vegajet::card_permission("%s")!=vegajet::CardPermission::open) return 2;'%(ind,b))
    inc=[i for i,l in enumerate(t) if l.startswith("#include")]
    t.insert(inc[0],'#include "tools/card_permission.hpp"')
    open(f,"w").write("\n".join(t)); print("ok",f,k+1,t[k+2].strip()[:90])
