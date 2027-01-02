#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compose a single static D04/D05 experiment in a new private CPU build tree."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
HY = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
import compose
from compose import B, sha, require

Z = B/"raw/boot1511"
NATIVE = B/"native"
BASE = B/"raw6g/build/engines/hy41"
PIN = "76af233d3572e2ed99360d407fa7a3079a5ab5a5d0e7cd5eb1c1b3531c8daca5"
HEAT = "5bac775d4ea0e0e1d6b50076aac35edcf42a9a7a2f3298f698ea427cbfeb5062"
GENERATOR = "e78e57ddf55a938f92252a29a3c81f0ada6861b11846db258bbca87cbf796b75"
DISPATCH = "03c7471f6d2758e73cb257be17f36d8674487b710ec8900729598ec62887ba84"
ENGINE, ROWS, COPY = "tools/hy41_engine.cpp", "tools/hy41_engine_rows.inc", "core/hy41_copy_draft.hpp"
PATCH = HY/"decode/D01-copy-index.patch"
MODES = ("adaptive4", "cap2", "fixed1", "fixed2", "fixed4", "fixed2gate")
ROUTES = ("stock", "indexed", "suffix", "dfly")
FILES = {
    "ops/kernels/vj_hy41_draft_skip.hip": "3beee683b6f67c3decf58ebaf33381b4c6c6c4ed21388c48c3daa81d40895060",
    COPY: "f313bbb209804d74686d3294fc33b92e3173d0969b3e9c03df97026991566494",
    "core/hy41_row_steps.hpp": "3b51c461d348b368dde971e1750842fdf73790e65bbc04539fa17434db588e2b",
    "core/hy41_ffn_abi.hpp": "753c6a671fc5bb188d63f81c36ffd60c8a9abfb2f2c307e1992d508ef2ba61a6",
    "core/hy41_draft_engine.hpp": "cee6b036dda93d13d0f60f9ed85b79047624fe84ee68976b0e1a9f70495b4ed7",
    "core/hy41_draft_check.hpp": "b9ac9d0b4b3e0e867b35a2d0da277184f221424c8ae66aa7a90cf3e0e96fa182",
    "core/hy41_draft_skip.hpp": "4164a34c6e25fd862885e51f8ca1fcef1a757d160592e27090833d5d0f2dd2ca",
    "core/hy41_draft.hpp": "07d38e920ef2e22e38257f0bb5b16f90e88948a4634f0a41f528b6ebfefa7214",
}
PRISTINE = {
    ENGINE: "c3a552b4a76dd11d87f70176c61c6abacffc26c8806bea2e1dabd5bc076b0d76",
    ROWS: "d240d469f18577732602777366224f14d4a5c443e49865c5b085fc13fae4d989",
}
GUARDED = {
    ENGINE: "4198750de3e838436f1f2e7ad2f91d6d2aa002395dff0c77c04d6fe819ccb618",
    ROWS: "a33e481ea8f95b23863935cda04419abca4813c52b3a00128159aae77e98c995",
    "core/heat_frame.hpp": HEAT,
}
HELPERS = {
    HERE/"FIXED2GATE.md": "7778eecad76ddb4153a30dd1a00339501ab6d212de8278233f7c9a7f5ad23851",
    HERE/"FIXED2GATE-VALIDATOR.md": "e9ca65b183d5fb0be15d29484ae4f820974511728a03dea2f44237bc2deab3de",
    PATCH: "f437936f458a85d2a969d48c30702f71fad25cae5cba9bee21190707dc79c6e5",
    HERE.parent/"compose.py": "7ecfca0d45caa004c5dd34a68e1a9d01906d93aac635d87be902c81cf8129d3e",
    HY/"trials/suffix.hpp": "602c19754dae73defa92b034086487ff5ebac978f2f39c0a8c12d56ebc18b490",
    HY/"trials/common.hpp": "844e10a7b27bda2a2b11b16d52c5123644e357d8c544e64ee8e5a15e8590a66e",
    HY/"trials/trial_config.hpp": "82301a45911eb369180d0a4cc365bb1c74ec01e3fb02c9c1c0426ae9f72047f2",
    HY/"trials/confidence.hpp": "e69c2696f233af1820a4a9bafe1561e761c1681afc89078dc12ab07d8b8ad1a8",
}


def once(body, a, b):
    require(body.count(a)==1, "wrong multiplicity: " + a)
    return body.replace(a, b)


def blockers():
    result=[]
    for name, anchor in (
        (ENGINE, "form[2] <= '4'"),
        (ENGINE, "a.draft8 = x[0] == '8'"),
        (ENGINE, "draft_ready[kSpecRows]"),
        ("core/hy41_ffn_abi.hpp", "kSiteRowsMax = 4u"),
        ("core/hy41_row_steps.hpp", "kSpecRows = 4;"),
        ("core/hy41_row_steps.hpp", "k > kSpecRows || lists"),
        ("core/hy41_draft.hpp", "kMaxDrafts = 7"),
        ("core/hy41_draft_engine.hpp", "if (q8 && (!c[0].weights8 || sw.rows != 3u))"),
        ("core/hy41_draft_skip.hpp", "kDraftSlots = 3u"),
    ):
        lines=(NATIVE/name).read_text().splitlines()
        hits=[i for i,line in enumerate(lines,1) if anchor in line]
        require(len(hits)==1, "unverified width constraint: "+anchor)
        result.append(dict(file=name,line=hits[0],source=lines[hits[0]-1].strip()))
    return dict(eligible=False,reason=" @spec8 selects Q8, not eight target rows. The Q8 layout, skip ABI,"
                " target list builder, buffers and dispatch are incompatible with seven proposals.".strip(),
                evidence=result)


def install(src, mode, route):
    require(mode in MODES and route in ROUTES, "unsupported profile")
    # D01 patch hunk only. Count storage and exact scan fallback without
    # changing the 128-visit cutoff, proposal selection or tie resolution.
    patch = PATCH.read_text().split("diff --git a/tests/", 1)[0]
    subprocess.run(["patch","--batch","--fuzz=0","-p1"], input=patch, text=True, cwd=src, check=True)
    text = (src/COPY).read_text()
    text = once(text, "class CopyDraftIndex {", """class CopyDraftIndex {
    uint64_t chain_ = 0;
public:
    uint64_t chain_fallbacks() const { return chain_; }
    uint64_t memory_bytes() const { return sizeof(uint32_t)*(head_.capacity()+prev_.capacity()); }
private:""")
    text = once(text, "if (++visited > 128) return copy_drafts(t, want, d);",
                "if (++visited > 128) { ++chain_; return copy_drafts(t, want, d); }")
    (src/COPY).write_text(text)
    dest = src/"tools/width"
    dest.mkdir()
    for path in [HERE/"policy.hpp", *(p for p in HELPERS if p.parent == HY/"trials")]:
        shutil.copyfile(path, dest/path.name)
    text = (src/ENGINE).read_text()
    inc = '#include "core/hy41_copy_draft.hpp"'
    text = once(text, inc, inc+'\n#include "width/policy.hpp"')
    case = "    Case live; Serve::Request ask; PrefixRam prefix_ram;"
    text = once(text, case, case+f"""
    constexpr width_trial::Policy trial_policy{{width_trial::Mode::{mode},width_trial::Route::{route}}};
    width_trial::Session trial_session;
    static_assert(kSpecRows==4u && kSiteRowsMax==4u);
    if (!A.spec || !A.copy || A.k!=4u || !A.draft8 || !A.drafth || !A.drafts || !A.draftj ||
        !A.draftk || !A.draftw || drafter.sw.drafts()!=3u || !drafter.sw.skip || spec_conf!=0.8f)
        die("width trial needs the three-slot screened Q8 @copy @k4 profile and --spec-conf 0.80");""")
    (src/ENGINE).write_text(text)
    text = (src/ROWS).read_text()
    steps = [
        ("    Row res[kSiteRowsMax];",
         "    Row res[kSiteRowsMax];\n    const bool trial_valid = trial_session.consume();"),
        ("    const uint32_t from = pos;", """    const uint32_t from = pos;
    width_trial::Request trial(trial_session, trial_valid, trial_policy, serve.on()?ask.session:"",
        !serve.on() || ask.fresh, serve.on() && source=="live", cs.tokens, from,
        last_pos>from ? last_pos-from : 0u, !serve.on() || ask.drafts);"""),
        ("uint32_t k = most(pos, std::min(A.k, last_pos - pos));",
         "uint32_t k = most(pos, std::min(trial_policy.cap(), last_pos - pos));"),
        ("const uint32_t match = A.copy && k > 1u && (!serve.on() || ask.drafts) ? copy_drafts(tokens, k - 1u, copied) : 0u;",
         "const uint32_t match = trial_policy.copies() && k > 1u && (!serve.on() || ask.drafts) ? trial.lookup(tokens, k - 1u, copied) : 0u;"),
        ("const float limit = row_age[A.k - 1u] >= 500u ? 0.0f : spec_conf;   // 0: all drafts are used, see row_age. One value for the cards (skipped slots) and for the rows below",
         """const float limit = trial_policy.limit(row_age[A.k - 1u], spec_conf);
                if (!(limit>=0.0f && limit<=1.0f)) die("width trial: invalid slot limit");"""),
        ("""if (drafter.sw.skip) ++slots_run[draft::draft_slots_needed(q.conf, n, limit)];
                k = std::min(k, rows_for(q.conf, n, limit));""",
         """const auto decision = trial_policy.decide(q.d, q.conf, n, limit, k);
                ++slots_run[decision.computed];
                k = decision.k;
                if constexpr (trial_policy.mode==width_trial::Mode::fixed2 ||
                              trial_policy.mode==width_trial::Mode::fixed2gate)
                    trial.capture(pos, q.d, q.conf, decision);"""),
        ("if (A.copy && pos + k < last_pos) build_early(pos + k, most(pos + k, std::min(A.k, last_pos - pos - k)), after_pass);",
         "if (trial_policy.copies() && pos + k < last_pos) build_early(pos + k, most(pos + k, std::min(trial_policy.cap(), last_pos - pos - k)), after_pass);"),
        ("        ++hist[hidden_row], t_round.push_back(us(r0, Clock::now()));",
         "        trial.round(k, hidden_row+1u, t_pass.back());\n        ++hist[hidden_row], t_round.push_back(us(r0, Clock::now()));"),
        ("    const double loop_us = us(g0, Clock::now());",
         """    trial.finish(tokens, halt || pos==last_pos);
    const double loop_us = us(g0, Clock::now());"""),
        ('    if (pos > from) std::printf("ROWS entry',
         '    trial.report(entry, cs.name.c_str());\n    if (pos > from) std::printf("ROWS entry'),
    ]
    for a,b in steps:
        text=once(text,a,b)
    if mode=="cap2":
        # Row 3 cannot be scheduled in this profile. Using its age forces
        # a zero threshold on every pass from 500 until the 700-pass
        # relay clear. Refresh the highest reachable row instead. The
        # native age_or_clear() still examines all four relay rows.
        text=once(text, "trial_policy.limit(row_age[A.k - 1u], spec_conf)",
                  "trial_policy.limit(row_age[trial_policy.cap() - 1u], spec_conf)")
    (src/ROWS).write_text(text)
    return [ENGINE, ROWS, COPY] + sorted(str(p.relative_to(src)) for p in dest.glob("*.hpp"))


def main(args):
    out=args.out.resolve()
    require(os.environ.get("HY41_HEAT_AUDIT")=="1","only pulse parent")
    require(out.parent==Z and not out.exists() and re.fullmatch(r"width-[a-z0-9.-]{1,60}",out.name),
            "fresh width directory required")
    inputs={**HELPERS, **{NATIVE/p:h for p,h in {**PRISTINE,**FILES}.items()},
            **{p:sha(p) for p in (HERE/"prepare.py",HERE/"policy.hpp")}}
    def recheck():
        require(all(p.is_file() and not p.is_symlink() and sha(p)==h for p,h in inputs.items()),
                "wrong native or helper identity")
    recheck()
    k8=blockers()
    out.mkdir(mode=0o700)
    compose.build(SimpleNamespace(profile="baseline",base=BASE,pin=PIN,heat=HEAT,
                  generator=GENERATOR,dispatch=DISPATCH,output=out/"parent",prepare=True))
    ref=out/"parent/source"
    require(sha(out/"parent/staged.sha256")=="0e1f491675dad3eef615c706e20be92d9dec814fe3a71c1f4822fb75757e1a0f"
            and all(sha(ref/p)==h for p,h in {**GUARDED,**FILES}.items()),"unexpected guarded parent")
    src=out/"source"
    shutil.copytree(ref,src,symlinks=True)
    changed=install(src,args.mode,args.route)
    tree={name:sha(src/name) for name in changed}
    record=dict(schema="hy41.width.native.1", mode=args.mode,route=args.route,k8=k8,source=tree,
                parent=PIN,native={**PRISTINE,**FILES},device_access=False,promoted=False)
    if args.build:
        subprocess.run(["bash",HY/"compile_host.sh",out/"host"],cwd=src,check=True)
        host=out/"host/hy41_flash"
        require(b"HY41WIDTH %zu" in host.read_bytes(),"missing diagnostic")
        record["host"]=sha(host)
    recheck()
    require(all(sha(src/p)==h for p,h in tree.items()),"candidate changed")
    subprocess.run(["sha256sum","-c","--quiet",out/"parent/staged.sha256"],cwd=ref,check=True)
    (out/"inputs.sha256").write_text("".join(f"{h}  {p}\n" for p,h in inputs.items()))
    (out/"result.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print("PASS offline width source",args.mode,args.route,record.get("host","prepare only"),sha(out/"result.json"))


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--mode",choices=MODES,required=True)
    parser.add_argument("--route",choices=ROUTES,required=True)
    parser.add_argument("--build",action="store_true",help="run compile_host.sh inside heavy.sh only")
    parser.add_argument("out",type=Path)
    main(parser.parse_args())
