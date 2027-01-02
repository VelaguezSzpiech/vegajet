"""Bottleneck test 2: attribute v_dot4_i32_i8 / v_dot2_f32_f16 usage to gfx906 kernels."""
import collections
import re
import subprocess
import sys

KINDS = ("v_dot4_i32_i8", "v_dot2_f32_f16", "v_dot2_i32_i16", "v_mul_i32_i24", "v_mac_f32")


def main(paths):
    total, kinds = collections.Counter(), collections.Counter()
    fn = None
    cur = collections.Counter()

    def flush(name, cnt):
        if name is None:
            return
        total[name] += 1
        for k, v in cnt.items():
            kinds[(name, k)] += v

    for f in paths:
        out = subprocess.run(["llvm-objdump-18", "-d", "--arch-name=amdgcn", "--mcpu=gfx906",
                              "--no-show-raw-insn", f], capture_output=True, text=True).stdout
        for line in out.splitlines():
            m = re.match(r"^[0-9a-f]+ <(.+)>:$", line.strip())
            if m:
                fn, cur = m.group(1), collections.Counter()
                continue
            if fn is None:
                continue
            total[fn] += 0
            for k in KINDS:
                if k in line:
                    cur[k] += 1
        flush(fn, cur)
        fn, cur = None, collections.Counter()
    score = collections.Counter()
    for (n, k), v in kinds.items():
        score[n] += v
    for name, _ in sorted(total.items(), key=lambda kv: -score[kv[0]]):
        d4 = kinds[(name, "v_dot4_i32_i8")]
        d2 = kinds[(name, "v_dot2_f32_f16")]
        m24 = kinds[(name, "v_mul_i32_i24")]
        if d4 + d2 + m24 == 0:
            continue
        print(f"dot4={d4:6d} dot2f16={d2:5d} muli24={m24:4d}  {name[:160]}")


if __name__ == "__main__":
    main(sys.argv[1:])
