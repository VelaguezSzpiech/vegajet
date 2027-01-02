"""path_rules.py LONG_CHAIN STEP_LIST OUT: the long-chain recorder with the rules for flagpeer / flagbeside that clrace3's step recorder has (same lines)."""
import sys
s=open(sys.argv[1]).read(); t=open(sys.argv[2]).read()
def r(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:80]); s=s.replace(a,b)
def l(k):
    x=[y for y in t.split('\n') if k in y]; assert len(x)==1,(k,len(x)); return x[0]+'\n'
r('    void wait(',l('void own(')+'    void wait(') if s.count('    void wait(')==1 else None
r('(s && f - s->va == FlowM6Layout::kStageHostReadyOff)','(s && f - s->va >= FlowM6Layout::kStageRowFlagOff && f - s->va <= FlowM6Layout::kStageHostReadyOff)')
r('n == "state_prepare" || n == "prepare_m6")','n == "state_prepare" || n == "prepare_m6" || n == "state_prepare_pf")')
r('u.RW(a.pub_arrive_va, 4); u.pub(a.pub_flag_va, a.pub_epoch); }','u.RW(a.pub_arrive_va, 4); u.pub(a.pub_flag_va, a.pub_epoch);\n        if (has(n, "_pf") && a.pad0) for (auto o : {a.out_peer, a.out_peer2}) u.own(o, a.pad0, a.pub_epoch); }')
r('n == "post_y_m6" || n == "hc_mix_m6" || n == "state_post_y" ||','n == "post_y_m6" || n == "hc_mix_m6" || n == "state_post_y" || n == "post_y_m6_pf" ||')
k=l('for (auto p : {a.y_peer, a.y_peer2}) u.own('); i=t.index(k); before=t[:i].rstrip('\n').split('\n')[-1]+'\n'; r(before,before+k)
assert 'void own(' in s; open(sys.argv[3],'w').write(s)
