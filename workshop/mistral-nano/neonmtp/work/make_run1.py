#!/usr/bin/env python3
"""Build one-load measurement JSONL files for smoke (1-card synth6m) and run1 (3-card real 40L)."""
import json

bench = [json.loads(l) for l in open('/srv/dev-bulk/builds/m5n/neonmtp/work/bench_prompts.jsonl') if l.strip()]
dev = [json.loads(l) for l in open('/srv/dev-bulk/builds/m5n/neonmtp/work/dev_prompts.jsonl') if l.strip()]

def emit(f, pid, ids, max_new, **kw):
    d = {"id": pid, "ids": ids, "max_new": max_new}
    d.update(kw)
    f.write(json.dumps(d) + "\n")

# 1) Fast 1-card smoke test on synth6m (tests raw, merge_m=1 vs 0, draft_full=0/1, mtp_shift=0/1, profile)
with open('/srv/dev-bulk/builds/m5n/neonmtp/work/smoke_wins.jsonl', 'w') as f:
    ids = [1, 10, 20, 30, 40, 50, 60, 70]
    emit(f, "s_raw", ids, 24, spec="off", merge_m="1", chunk="1")
    emit(f, "s_mtp_short_m1", ids, 24, spec="mtp", k="3", draft_full="0", mtp_shift="0", merge_m="1")
    emit(f, "s_mtp_full_m1", ids, 24, spec="mtp", k="3", draft_full="1", mtp_shift="0", merge_m="1")
    emit(f, "s_mtp_full_m0", ids, 24, spec="mtp", k="3", draft_full="1", mtp_shift="0", merge_m="0")
    emit(f, "s_mtp_shift1", ids, 24, spec="mtp", k="3", draft_full="1", mtp_shift="1", merge_m="1")
    emit(f, "s_prof", ids, 12, spec="mtp", k="3", draft_full="0", mtp_shift="0", merge_m="1", profile="1")

# 2) Real-weight 3-card single-load baseline measurement sweep
with open('/srv/dev-bulk/builds/m5n/neonmtp/work/run1_real_sweep.jsonl', 'w') as f:
    # Warm raw
    emit(f, "warm_raw", dev[0]["ids"][:20], 8, spec="off", merge_m="1", chunk="1")
    # Held-out RAW baseline (6 prose x 220 = 1,320 tok + 3 code x 220 = 660 tok)
    for p in bench:
        emit(f, "raw__" + p["id"], p["ids"], p["max_new"], spec="off", merge_m="1", chunk="1")
    # Warm MTP
    emit(f, "warm_mtp", dev[0]["ids"][:20], 8, spec="mtp", k="3", draft_full="0", mtp_shift="0", merge_m="1")
    # Held-out MTP baseline: shortlist=32768, k=3
    for p in bench:
        emit(f, "mtp32k__" + p["id"], p["ids"], p["max_new"], spec="mtp", k="3", draft_full="0", mtp_shift="0", merge_m="1")
    # Held-out MTP full vocab: 262144, k=3
    for p in bench:
        emit(f, "mtp262k__" + p["id"], p["ids"], p["max_new"], spec="mtp", k="3", draft_full="1", mtp_shift="0", merge_m="1")
    # Disjoint DEV ablations (NEVER on bench!)
    for p in dev:
        emit(f, "devraw__" + p["id"], p["ids"], p["max_new"], spec="off", merge_m="1")
    for p in dev:
        emit(f, "dev_shift0__" + p["id"], p["ids"], p["max_new"], spec="mtp", k="3", draft_full="1", mtp_shift="0", merge_m="1")
    for p in dev:
        emit(f, "dev_shift1__" + p["id"], p["ids"], p["max_new"], spec="mtp", k="3", draft_full="1", mtp_shift="1", merge_m="1")
    # Dev fixed-K timing (M=2, M=3, M=4 verify timings)
    emit(f, "dev_k1__dev_aqueduct", dev[0]["ids"], 120, spec="mtp", k="1", draft_full="1", mtp_shift="0", merge_m="1")
    emit(f, "dev_k2__dev_aqueduct", dev[0]["ids"], 120, spec="mtp", k="2", draft_full="1", mtp_shift="0", merge_m="1")
    # Profiles on dev_aqueduct (short 24-token runs)
    emit(f, "prof_raw", dev[0]["ids"], 24, spec="off", merge_m="1", profile="1")
    emit(f, "prof_mtp_k3_32k", dev[0]["ids"], 24, spec="mtp", k="3", draft_full="0", mtp_shift="0", merge_m="1", profile="1")
    emit(f, "prof_mtp_k3_262k", dev[0]["ids"], 24, spec="mtp", k="3", draft_full="1", mtp_shift="0", merge_m="1", profile="1")
    emit(f, "prof_mtp_k1_32k", dev[0]["ids"], 24, spec="mtp", k="1", draft_full="0", mtp_shift="0", merge_m="1", profile="1")

print("Wrote smoke_wins.jsonl and run1_real_sweep.jsonl")
