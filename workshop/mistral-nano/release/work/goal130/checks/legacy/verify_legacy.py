#!/usr/bin/env python3
"""CPU-only check of the fourteen historical gfx906 modules used by n32fused."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[3] / "src"
REL = Path("ops/kernels/m5n")
BANK = HERE.parents[2] / "n32fused"
FULL = HERE.parent / "full"
OUT = HERE / "minimal"
ROCM = Path(os.environ.get("VEGAJET_ROCM_PATH", "/srv/dev/opt/therock-7.12"))
REV = "f2bb092f0e195276e95dd8d73ca9286b3e029054"
FILES = {
    "vj_m5n_attn_body.hiph": "0ac97c195cbf92cef3189b8d13b18e57435fac19ea5bd1f2af4fed9ff2222a6f",
    "vj_m5n_gemm_q8.hip": "104c0e8f4d800ef2985fe0b0f223ac119fd4d4c84d795562d32383a94ff53d72",
    "vj_m5n_moe_prefill.hip": "f9b2294dd6265639a4766bd67b6faa821287c4b870d49025df8636deb883475a",
}
REBUILD = set(("gemm_q8 gemm_q8_wide lanes lanes2 moe_prefill multi multi2 overlap_m "
               "split8 stage1 stage1_m stage1_quick stage2 wide").split())
NAMES = {"long20_vj_m5n_" + x + ".co" for x in REBUILD}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rebuild(name):
    filename = name.removeprefix("long20_").removesuffix(".co") + ".hip"
    path = (OUT if filename in FILES else SRC) / REL / filename
    bundle = OUT / (name + ".hsaco")
    cmd = [ROCM / "bin/hipcc", "--offload-arch=gfx906", "--genco", "-fuse-cuid=none",
           "-O3", "-std=c++17", "-I"+str(OUT), "-I"+str(SRC), "-DM5N_LONG_SWARM",
           "-I"+str(SRC / REL), "-x", "hip", path, "-o", bundle]
    extract = [ROCM / "lib/llvm/bin/clang-offload-bundler", "--type=o", "--unbundle",
               "--input="+str(bundle), "--targets=hipv4-amdgcn-amd-amdhsa--gfx906",
               "--output="+str(OUT / name)]
    for args in (cmd, extract):
        subprocess.run(args, check=True, env={**os.environ, "TMPDIR": str(HERE)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true", help="regenerate only the fourteen audit copies")
    args = parser.parse_args()
    pairs = [line.split() for line in (BANK / "SHA256SUMS").read_text().splitlines()]
    expected = {name: h for h, name in pairs}
    if len(pairs) != 113 or len(expected) != 113 or set(expected) != {"vj_m5n_engine"} | {p.name for p in BANK.glob("*.co")}:
        raise ValueError("unexpected n32fused manifest membership")
    if any(digest(BANK / name) != checksum for name, checksum in expected.items()):
        raise ValueError("release manifest differs from installed files")
    if args.compile:
        (OUT / REL).mkdir(parents=True, exist_ok=True)
    for name, expected_sha in FILES.items():
        path = OUT / REL / name
        if args.compile:
            data = subprocess.check_output(["git", "-C", SRC, "show", f"{REV}:{REL}/{name}"])
            if sha256(data).hexdigest() != expected_sha:
                raise ValueError("historical source mismatch " + name)
            path.write_bytes(data)
        if digest(path) != expected_sha:
            raise ValueError("historical source digest mismatch " + name)
    if args.compile:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(rebuild, sorted(NAMES)))
    raw = {name for name, h in expected.items() if digest(FULL / name) != h}
    if raw not in (NAMES, set()):
        raise ValueError(f"unexplained changes in clean build: {sorted(raw ^ NAMES)}")
    if any(digest((OUT if name in NAMES else FULL) / name) != h for name, h in expected.items()):
        raise ValueError("merged overlay and clean-build digests do not match production")
    print(f"PASS. {len(raw)} clean-build differences. 14/14 overlay objects and 113/113 combined hashes match.")


if __name__ == "__main__":
    main()
