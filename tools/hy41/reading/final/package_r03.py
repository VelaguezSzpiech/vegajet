#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU assembly of two isolated HY41 diagnostic runtimes. No activation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
HY = HERE.parents[1]
G = HY / "determinism/g"
sys.path.insert(0, str(G))
from stage5 import BASE, HEAT, RUNTIME, verify
from stage import require, sha

ROOT = Path(os.environ["DEV_BULK"]).resolve() / "builds/hy41/cert-1229-1229/raw/r03"
REFERENCE = ROOT.parents[1] / "raw5/build/engines/hy41"
ORIGINAL = "77ed1a090232de4c4a4e992377e7a47cf9313ba6e011380fbb9aa9ae6be6293f"
HOST = "feba1ad09813c69512d3718536c6778310c3834ce00a5bf4f971920452ee6ea2"
STAGED = "7ac0538bdc9bbca73c3c71a661f585e67986bb61def65ecee21c9d754d502c77"
MODES = {"control": "0\n", "cut": "1\n"}
PULSE_REF = ROOT.parents[1] / "raw6g/build/engines/hy41"
PULSE_BASE = "76af233d3572e2ed99360d407fa7a3079a5ab5a5d0e7cd5eb1c1b3531c8daca5"
PULSE_HOST = "fb5b4b84c0d8d75891d62176b34fd242ec04aec90fcb60c6c86e27b8970d2288"
PULSE_SOURCE = "e36dcb92adec4cd22769c9557907caf82a803bbda0e0d52c144af77f604d44cd"
PULSE_FRAME = "5bac775d4ea0e0e1d6b50076aac35edcf42a9a7a2f3298f698ea427cbfeb5062"
PULSE_RUNTIME = {
    "control": "dcb4bfd5848a5e6902f1d35dba549aa37920434ff2b1eba93519255887a84992",
    "cut": "4ae7f49c58801e119e37c6f505a3b06b8663e2e15c6e2113cca38da1b501e41d",
}
TIMED_GUARD = "90393b72611897e59093a703a0a6ffbac1215770c7cf3d10a85cb7f127ce0299"
SPLIT_GUARD = "bc3ca9b5bd623522b35c07eb82b2b74c0895cf77c0470fc9643ee2183537c3b9"
PAIRED_GUARD = "ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6"
PAIRED_RUNTIME = {
    "control": "c5d236515ebcd8d2e290a262c5be56d8de00f7d3bace3c791594715fca22b6bb",
    "cut": "d0151c9b7a46917634ae95854248e36327166f35fc4f0edda271291f1260e3b7",
}
SPLIT_RUNTIME = {
    "control": "56fa476009d64180d2e1d4e98e54450daa57aa8c6e39193aa2058d59c6eb908a",
    "cut": "0f116f0506b565b6d0a070ca9e7f4ca43850550d11f28cc6e1630fd1e73ec51a",
}
TIMED_RUNTIME = {
    "control": "7547e7a4108ffd6855fa592b830f5edf905800a16cf1820384bd8eb08417cd11",
    "cut": "08239b3d468b4410b165f5e7e8430e5e5d269184d5293bdd39ec854b893724cd",
}
HELPERS = {
    G / "stage.py": "8a78e947b66548e77bb5df2605a7100a4926c6f063cbc6b2afe130251e570ae3",
    G / "stage5.py": "725479c8841172515595e5c75479a6696b4bb18becf18a81fedfb198f5e5417a",
}


def adapter(src):
    # The supervisor deliberately discards inherited HY41_* variables.
    # Trusted activation is part of the signed-off private package.
    start = '    def start(self):\n'
    anchor = '        if not a.stock: env.update('
    require(src.count(start) == src.count(anchor) == 1, "unexpected HY41 adapter")
    src = src.replace(start, start + r"""        if (not a.stock or a.prefix_ram or a.more or a.no_drafts or a.mod != H or
                a.engine != H + '/hy41_flash' or a.ctx not in (262144, 524288, 1048576) or
                os.getenv('HY41_TRACE_COMMITTED') != '2' or os.getenv('HY41_RESET_FAR_PADDING') != '1' or
                'HY41_R03_CUT' in os.environ or 'HY41_OVERLAY_BASE' in os.environ):
            raise SystemExit('invalid R03 diagnostic envelope')
        with open(H + '/r03-mode', 'rb') as f:
            mode = f.read()
        if mode not in (b'0\n', b'1\n'):
            raise SystemExit('invalid R03 mode')
""")
    src = src.replace(anchor, "        env['HY41_R03_CUT'] = mode[:1].decode('ascii')\n" + anchor)
    compile(src, "hy41_serve.py", "exec")
    return src


def expected(mode, pulse=False):
    require(mode in MODES, "invalid mode")
    require(all(sha(p) == h for p, h in HELPERS.items()), "staging helper changed")
    require(sha(REFERENCE / "runtime.sha256") == RUNTIME, "wrong guarded runtime")
    entries = verify(REFERENCE)
    require(all(entries.get(k) == v for k, v in BASE.items()) and
            entries["hy41_flash"] == ORIGINAL and "r03-mode" not in entries and
            (REFERENCE / "diagnostic").read_text().strip() == "1" and
            (REFERENCE / "watch.uid").read_text().strip() == "a000000000000003",
            "wrong profile, monitor, adapter or guarded host")
    if pulse:
        require(sha(PULSE_REF / "runtime.sha256") == PULSE_BASE,"unknown guarded parent")
        parent = verify(PULSE_REF)
        changed = {k for k in entries if parent.get(k) != entries[k]}
        require(parent.keys() == entries.keys() and
                changed == {"hy41_flash","guarded.py","hy41_serve.py"}, "parent delta")
        entries = parent
    root = PULSE_REF if pulse else REFERENCE
    added = {"r03-mode": MODES[mode], "hy41_serve.py": adapter((root / "hy41_serve.py").read_text())}
    entries.update({k: hashlib.sha256(v.encode()).hexdigest() for k, v in added.items()})
    entries["hy41_flash"] = PULSE_HOST if pulse else HOST
    manifest = "".join(f"{digest}  {name}\n" for name, digest in sorted(entries.items()))
    return entries, added, manifest


def identify(build, mode):
    pin = sha(build / "runtime.sha256")
    paired = pin == PAIRED_RUNTIME.get(mode)
    split = paired or pin == SPLIT_RUNTIME.get(mode)
    timed = split or pin == TIMED_RUNTIME.get(mode)
    pulse = timed or pin == PULSE_RUNTIME.get(mode)
    entries, _, manifest = expected(mode,pulse)
    if timed:
        entries["guarded.py"] = PAIRED_GUARD if paired else SPLIT_GUARD if split else TIMED_GUARD
        manifest = "".join(f"{h}  {name}\n" for name,h in sorted(entries.items()))
    require(build.resolve() == build and (build / "runtime.sha256").read_bytes() == manifest.encode()
            and verify(build) == entries and (build / "BUILT").read_bytes() == b"ok\n",
            "R03 runtime differs from guarded base plus sealed host, mode and adapter")
    require({str(p.relative_to(build)) for p in build.rglob("*") if not p.is_dir()}
            == set(entries) | {"BUILT", "runtime.sha256"}, "foreign runtime member")
    return dict(mode=mode, host=entries["hy41_flash"], reference=PULSE_BASE if pulse else RUNTIME,
                source=PULSE_SOURCE if pulse else STAGED, heat=PULSE_FRAME if pulse else HEAT,
                runtime=sha(build / "runtime.sha256"), marker=entries["r03-mode"],
                adapter=entries["hy41_serve.py"], arm=entries["arm.txt"],
                guard=entries["guarded.py"], watch=entries["watch.so"])


def stage(host, output, mode):
    require(host.is_relative_to(ROOT) and output.is_relative_to(ROOT) and
            not output.exists() and output.parent.is_dir(), "new private R03 output required")
    require(sha(host / "build/hy41_flash") == HOST and sha(host / "staged.sha256") == STAGED
            and sha(host / "source/core/heat_frame.hpp") == HEAT, "unrecognized host or staged sources")
    for path in ("inputs.sha256", "staged.sha256"):
        subprocess.run(["sha256sum", "--quiet", "-c", host / path], cwd=host / "source", check=True)
    entries, added, manifest = expected(mode)
    output.mkdir(mode=0o700)
    build = output / "build/engines/hy41"
    build.mkdir(parents=True)
    for name in sorted(entries):
        dest = build / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if name in added:
            dest.write_text(added[name])
        else:
            src = host / "build/hy41_flash" if name == "hy41_flash" else REFERENCE / name
            shutil.copy2(src, dest)
    (build / "runtime.sha256").write_text(manifest)
    subprocess.run(["sha256sum", "--quiet", "-c", "runtime.sha256"], cwd=build, check=True)
    (build / "BUILT").write_text("ok\n")
    result = identify(build, mode)
    result["assembly"] = sha(Path(__file__))
    (output / "assembly.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("host", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.host.resolve(), args.output.resolve(), args.mode)
