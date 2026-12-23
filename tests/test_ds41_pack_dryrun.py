# SPDX-License-Identifier: AGPL-3.0-only
# `vegajet bench <pack> --tp 3 --dry-run` on a converted DS41 pack: rc 0 and the gate lines. rc 77 (skip) when the pack is absent.
import json, os, re, subprocess, sys
vegajet, pack = sys.argv[1], sys.argv[2]
if not pack or not os.path.exists(os.path.join(pack, "pack.json")):
    sys.exit(77)
if len(sys.argv) > 3 and sys.argv[3] == "--router-fusion":
    with open(os.path.join(pack, "pack.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    if (manifest.get("model", {}).get("n_layer") != 40 or
            manifest.get("prune", {}).get("kept_experts") != 136):
        sys.exit(77)  # Recipe D 40L + R3/K6 is the fixture for this A/B
    env = dict(os.environ, VJ_DS41_K7_MOE="1", VJ_DS41_ZERO_VM_BLOCKS="1",
               VJ_DS41_FUSE_BOUNDARY="1", VJ_DS41_ROUTER_GEMV="0", VJ_DS41_ROUTER_FUSED="0",
               VJ_DS41_DSPARK="0", VJ_DS41_FUSE_QKV="1", VJ_DS41_RMS_QUANT="1", VJ_DS41_FUSE_ROPE_RING="1",
               VJ_DS41_SHARD_ATTN_TP3="1", VJ_DS41_K7_FUSE_Q="1", VJ_DS41_FUSE_WO_Q="1")
    counts = []
    for enabled in ("0", "1"):
        env["VJ_DS41_FUSE_ATTN_PRE"] = enabled
        r = subprocess.run([vegajet, "bench", pack, "--tp", "3", "--dry-run"],
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0, (enabled, r.stdout, r.stderr)
        m = re.search(r"recipe: d-trunk-w4, tp 3, (\d+) launches/token, lowered backbone 40/40, "
                      r"generic fallbacks 0, bad descriptors 0", r.stdout)
        assert m and "TokenPlan::missing = 0" in r.stdout and "dry-run: PASS" in r.stdout, r.stdout
        counts.append(int(m[1]))
    assert counts[0] - counts[1] == 40, counts
    print(f"Recipe D raw router fusion: {counts[0]} -> {counts[1]} launches/token; 0 bad descriptors in both plans")
    sys.exit(0)

out = ""
for form in ([vegajet, "bench", pack, "--tp", "3", "--dry-run"], [vegajet, "bench", "--pack", pack, "--tp", "3", "--dry-run"]):
    r = subprocess.run(form, capture_output=True, text=True)
    out = r.stdout
    assert r.returncode == 0, (form, r.returncode, out[-2000:], r.stderr[-500:])
for must in ("TokenPlan::missing = 0", "accepted as bf16", "vj_moe_dot8_swl10.hsaco", "ds41-dump-hidden/1",
             "dry-run: PASS", "READ_FIXED is never used", "0 missing, 0 mismatched"):
    assert must in out, must
assert "ERROR:" not in out
print("pack dry-run OK")
