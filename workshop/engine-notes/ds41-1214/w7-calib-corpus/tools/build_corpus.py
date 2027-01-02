#!/usr/bin/env python3
"""Build the balanced 5-domain calibration corpus for DeepSeek-V4.1-Flash-1214.

Run with the tokenizers-capable interpreter, isolated from user site-packages:

    $HOME/venvs/hfconvert/bin/python -I tools/build_corpus.py

Outputs (in the work directory):
    calib_ds41_5domain.jsonl   one conversation per line (messages, rendered prompt, token span, domain)
    calib_tokens.npy           int32 token ids, all conversations concatenated
    calib_domains.npy          uint8 domain id per token (aligned with calib_tokens.npy)
    calib_meta.json            per-domain / per-conversation counts

Every prompt is rendered by the checkpoint's own encoding.py (copied verbatim into ref/) and tokenized
with the checkpoint's tokenizer.json. Content is generated deterministically (seed 1214): snippets from the
Python standard library, computed math, templated shell/build transcripts, tool-call traces, and hand-written prose.
No personal paths, usernames, hosts, or credentials are emitted; verify_corpus.py enforces that.
"""

from __future__ import annotations

import ast
import difflib
import json
import math
import os
import random
import re
import sys
from fractions import Fraction

import numpy as np
from tokenizers import Tokenizer

WORK = "/srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus"
sys.path.insert(0, os.path.join(WORK, "ref", "encoding_ds41_1214"))
import encoding as E  # noqa: E402  (vendored, unmodified copy of the checkpoint's encoding.py)

TOKENIZER = "$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json"
SEED = 1214
PER_DOMAIN = 40          # conversations per domain (balanced 20% each)
MULTI_PER_DOMAIN = 8     # of which multi-turn
DOMAINS = ["repo_coding", "terminal_devops", "math_reasoning", "tool_json", "general_prose"]
rng = random.Random(SEED)


# =========================================================================== domain 1: repository coding
STDLIB_MODULES = ["textwrap", "shlex", "fnmatch", "colorsys", "bisect", "graphlib", "keyword",
                  "glob", "posixpath", "string", "heapq", "base64", "difflib"]


def stdlib_functions():
    import importlib.util
    out = []
    for mod in STDLIB_MODULES:
        spec = importlib.util.find_spec(mod)
        if not spec or not spec.origin or not spec.origin.endswith(".py"):
            continue
        with open(spec.origin, encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                n = node.end_lineno - node.lineno + 1
                if 5 <= n <= 90:
                    seg = ast.get_source_segment(src, node)
                    if seg:
                        out.append((mod, node, seg))
    return out


def edge_case_for(node: ast.FunctionDef) -> str:
    names = [a.arg for a in node.args.args]
    if any(n in ("n", "count", "width", "size", "k") for n in names):
        return "non-positive or zero values for the numeric parameter, which the function may reject or treat specially"
    if any(n in ("s", "text", "string", "line", "path", "pat", "name") for n in names):
        return "an empty string, which should return the same empty result without an exception"
    if any(n in ("a", "x", "seq", "items", "heap", "a_list") for n in names):
        return "an empty sequence, where the loop body never runs and the default return value matters"
    return "a None argument, which typically raises TypeError before any logic runs"


def repo_stdlib_explain(funcs):
    mod, node, code = rng.choice(funcs)
    doc = ast.get_docstring(node) or f"Helper implemented in the {mod} module."
    first = doc.strip().splitlines()[0].rstrip(".")
    user = ("Here is a function from the Python standard library. Explain what it does in two or three sentences, "
            "then name one edge case a caller should handle.\n\n```python\n" + code + "\n```")
    answer = (f"`{node.name}` {first[0].lower() + first[1:]}. It is defined in `{mod}` and takes "
              f"{len(node.args.args)} positional parameter(s): "
              f"{', '.join(a.arg for a in node.args.args) or 'none'}.\n\n"
              f"Edge case: passing {edge_case_for(node)}. Check the return value explicitly in that situation "
              f"instead of assuming a non-empty result.")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def repo_rename_diff(funcs):
    mod, node, code = rng.choice(funcs)
    locs = sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                   and n.id not in {a.arg for a in node.args.args} and len(n.id) > 1})
    if not locs:
        return repo_stdlib_explain(funcs)
    old = rng.choice(locs)
    new = old + "_" + rng.choice(["val", "tmp", "cur", "item", "buf"])
    renamed = re.sub(r"\b%s\b" % re.escape(old), new, code)
    diff = "".join(difflib.unified_diff(code.splitlines(True), renamed.splitlines(True),
                                        fromfile=f"{mod}.py", tofile=f"{mod}.py"))
    user = (f"Rename the local variable `{old}` to `{new}` throughout this function and show the diff.\n\n"
            f"```python\n{code}\n```")
    answer = (f"Renamed `{old}` to `{new}` in every occurrence inside `{node.name}`. The function's behaviour "
              f"is unchanged; only the identifier moved. Diff:\n\n```diff\n{diff}```")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


# hand-written bug-review snippets: (lang, name, correct, bug-replacement pair, explanation)
SNIPPETS = [
    ("C++", "RingBuffer",
     "template <typename T, size_t N>\nclass {Name} {{\n  T buf_[N];\n  size_t head_ = 0, count_ = 0;\npublic:\n"
     "  bool push(const T& v) {{\n    if (count_ == N) return false;\n    buf_[(head_ + count_) % N] = v;\n"
     "    ++count_;\n    return true;\n  }}\n}};\n",
     ("if (count_ == N) return false;", "if (count_ > N) return false;"),
     "The full check is `count_ == N`. With `count_ > N` the buffer is never detected as full, so the next push "
     "overwrites the oldest element silently."),
    ("HIP", "vec_add",
     "__global__ void {name}(const float* a, const float* b, float* c, int n) {{\n"
     "  int i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < n) c[i] = a[i] + b[i];\n}}\n",
     ("if (i < n)", "if (i <= n)"),
     "Threads are launched in whole blocks, so the bounds check is what protects the last block. `i <= n` lets "
     "thread `n` write one element past the end of `c`."),
    ("Rust", "parse_kv",
     "fn {name}(line: &str) -> Option<(&str, &str)> {{\n    let (k, v) = line.split_once('=')?;\n"
     "    let k = k.trim();\n    if k.is_empty() {{ return None; }}\n    Some((k, v.trim()))\n}}\n",
     ("let (k, v) = line.split_once('=')?;", "let mut parts = line.split('=');\n    let k = parts.next()?;\n    let v = parts.next().unwrap_or(\"\");"),
     "`split('=')` keeps splitting at every equals sign, so `a=b=c` silently yields the value `b` and drops `=c`. "
     "`split_once` splits only at the first one."),
    ("TypeScript", "debounce",
     "export function {name}<A extends unknown[]>(fn: (...a: A) => void, ms: number) {{\n"
     "  let t: ReturnType<typeof setTimeout> | undefined;\n  return (...a: A) => {{\n"
     "    clearTimeout(t);\n    t = setTimeout(() => fn(...a), ms);\n  }};\n}}\n",
     ("    clearTimeout(t);\n", ""),
     "Without `clearTimeout`, every call schedules its own timer, so `fn` fires once per keystroke instead of once "
     "after the burst of calls settles."),
    ("C++", "FileGuard",
     "class {name} {{\n  FILE* f_;\npublic:\n  explicit {name}(const char* p) : f_(std::fopen(p, \"rb\")) {{}}\n"
     "  ~{name}() {{ if (f_) std::fclose(f_); }}\n  FILE* get() const {{ return f_; }}\n}};\n",
     ("  ~{name}() {{ if (f_) std::fclose(f_); }}\n", "  ~{name}() {{ }}\n"),
     "The destructor is what releases the handle on every return path. Removing it leaks one file descriptor per "
     "guard object, which only shows up under load."),
    ("Python", "LRUCache",
     "class {name}:\n    def __init__(self, cap):\n        self.cap = cap\n        self.data = collections.OrderedDict()\n\n"
     "    def get(self, key):\n        if key not in self.data:\n            return None\n"
     "        self.data.move_to_end(key)\n        return self.data[key]\n\n"
     "    def put(self, key, value):\n        self.data[key] = value\n        self.data.move_to_end(key)\n"
     "        if len(self.data) > self.cap:\n            self.data.popitem(last=False)\n",
     ("        self.data.move_to_end(key)\n        return self.data[key]", "        return self.data[key]"),
     "Without `move_to_end` on a hit, a frequently read key stays at the old end of the ordering and is evicted "
     "first. The cache then behaves like FIFO instead of LRU."),
    ("Rust", "bsearch",
     "fn {name}(xs: &[i32], target: i32) -> Option<usize> {{\n    let (mut lo, mut hi) = (0usize, xs.len());\n"
     "    while lo < hi {{\n        let mid = lo + (hi - lo) / 2;\n        match xs[mid].cmp(&target) {{\n"
     "            std::cmp::Ordering::Less => lo = mid + 1,\n            std::cmp::Ordering::Greater => hi = mid,\n"
     "            std::cmp::Ordering::Equal => return Some(mid),\n        }}\n    }}\n    None\n}}\n",
     ("let mid = lo + (hi - lo) / 2;", "let mid = (lo + hi) / 2;"),
     "The midpoint form `lo + (hi - lo) / 2` cannot overflow. `(lo + hi) / 2` can overflow for large indices in "
     "a fixed-width integer type, which is rare but a real failure mode."),
    ("C++", "prune",
     "void {name}(std::vector<int>& v, int bad) {{\n  for (auto it = v.begin(); it != v.end();) {{\n"
     "    if (*it == bad) it = v.erase(it);\n    else ++it;\n  }}\n}}\n",
     ("    if (*it == bad) it = v.erase(it);\n    else ++it;", "    if (*it == bad) v.erase(it);\n    ++it;"),
     "`erase` invalidates `it` and returns the next valid iterator. Ignoring the return value and then "
     "incrementing `it` is undefined behaviour as soon as an element is removed."),
]
NAME_POOLS = {"C++": ["Ring", "Queue", "Fifo"], "HIP": ["add_kernel", "vadd"], "Rust": ["lookup", "split_pair"],
              "TypeScript": ["throttleable", "settle"], "Python": ["Cache", "ItemCache"]}


def repo_snippet_fix():
    lang, name, correct_t, (good_frag, bug_frag), why = rng.choice(SNIPPETS)
    nm = rng.choice(NAME_POOLS.get(lang, [name]))
    correct = correct_t.format(Name=nm, name=nm.lower(), N=8)
    good = good_frag.format(name=nm) if "{" in good_frag else good_frag
    bad = bug_frag.format(name=nm) if "{" in bug_frag else bug_frag
    assert good in correct, (lang, good)  # the injected bug must correspond to a real fragment of the snippet
    buggy = correct.replace(good, bad, 1)
    assert buggy != correct
    diff = "".join(difflib.unified_diff(buggy.splitlines(True), correct.splitlines(True),
                                        fromfile="buggy", tofile="fixed"))
    fence = {"C++": "cpp", "HIP": "cpp", "Rust": "rust", "TypeScript": "typescript", "Python": "python"}[lang]
    user = f"This {lang} code passed review but I think it has a bug. Find it, explain it, and show the fix as a diff.\n\n```{fence}\n{buggy}```"
    answer = f"{why}\n\nFix:\n\n```diff\n{diff}```"
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def domain_repo_exchanges():
    funcs = stdlib_functions()
    out = []
    for i in range(PER_DOMAIN):
        k = i % 4
        if k in (0, 1):
            msgs = repo_stdlib_explain(funcs)
        elif k == 2:
            msgs = repo_rename_diff(funcs)
        else:
            msgs = repo_snippet_fix()
        out.append({"messages": msgs, "mode": "chat"})
    return out


# =========================================================================== domain 2: terminal / devops
def _hex(n=7):
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def term_git_rebase():
    br = rng.choice(["feature/cache-warmup", "fix/timeout-retry", "feat/metrics-export"])
    f = rng.choice(["src/config.rs", "lib/net/client.py", "include/pool.hpp", "web/api.ts"])
    tr = (f"$ git rebase origin/main\nAuto-merging {f}\nCONFLICT (content): Merge conflict in {f}\n"
          "error: could not apply {h}... {msg}\nhint: Resolve all conflicts manually, mark them as resolved with\n"
          "hint: \"git add/rm <conflicted_files>\", then run \"git rebase --continue\".\n$ git status --short\n"
          f"UU {f}\n").format(h=_hex(), msg=rng.choice(["add retry budget", "tighten timeout", "export counters"]))
    user = f"I'm rebasing `{br}` onto main and got this:\n\n```\n{tr}```\nWhat is the safe way out?"
    answer = (f"Open `{f}`, resolve the `<<<<<<<` / `=======` / `>>>>>>>` blocks keeping both intents, then:\n\n"
              f"```bash\ngit add {f}\ngit rebase --continue\n```\n\nIf the resolution gets messy, `git rebase --abort` "
              "returns the branch to exactly where it was before you started, and you can retry with a smaller "
              "set of commits or `git rebase -i` to squash first.")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def term_reflog():
    h = _hex(); br = rng.choice(["release/2.4", "wip/scheduler", "exp/quantize"])
    user = (f"I ran `git reset --hard HEAD~3` on {br} by mistake and lost three commits. "
            f"The last one I remember was {h}. How do I get them back?")
    answer = ("Nothing is lost until git garbage-collects it, and `reflog` still records the old tip:\n\n"
              "```bash\ngit reflog -n 10\n# find the entry just before the reset, e.g. HEAD@{1}\n"
              f"git branch recovered-{br.split('/')[-1]} HEAD@{{1}}\ngit log --oneline -n 5 recovered-{br.split('/')[-1]}\n```\n\n"
              "Once you confirm the commits are right, merge or cherry-pick them back. Do not run `git gc --prune=now` "
              "until the recovery is done.")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def term_bisect():
    good, bad = _hex(), _hex()
    user = ("A latency regression appeared somewhere between a known-good and a known-bad commit. Write a bisect "
            f"run that marks commits automatically. good={good} bad={bad}; the check is `make bench-quick` and it "
            "must exit 0 on good commits.")
    answer = ("Use `git bisect run` so the search is fully scripted:\n\n```bash\n"
              f"git bisect start {bad} {good}\ngit bisect run sh -c 'make -s bench-quick' \n"
              "git bisect log > bisect.log\ngit bisect reset\n```\n\n"
              "`git bisect run` marks a commit good on exit 0, bad on exit 1-127, and skips it on 125, so use `exit 125` "
              "in the script for commits that do not build.")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def term_cmake_missing():
    pkg = rng.choice(["Eigen3", "OpenSSL", "ZLIB", "LLVM", "nlohmann_json"])
    user = ("cmake configure fails:\n\n```\nCMake Error at CMakeLists.txt:12 (find_package):\n"
            f"  By not providing \"Find{pkg}.cmake\" in CMAKE_MODULE_PATH this project has\n"
            f"  asked CMake to find a package configuration file provided by \"{pkg}\", but CMake did not\n"
            f"  find one.\n\n  Could not find a package configuration file provided by \"{pkg}\"\n```\n"
            "The package is installed under /opt/toolchain. What should I set?")
    answer = (f"CMake is not looking in your prefix. Point it at the install tree instead of editing the project:\n\n"
              f"```bash\ncmake -S . -B build -DCMAKE_PREFIX_PATH=/opt/toolchain/{pkg.lower()} -DCMAKE_BUILD_TYPE=Release\n"
              f"# confirm the config file is visible\nfind /opt/toolchain/{pkg.lower()} -iname '{pkg}Config.cmake' -o -iname '{pkg.lower()}-config.cmake'\n```\n\n"
              "`CMAKE_PREFIX_PATH` is searched for `<Pkg>Config.cmake` files. If the find still fails, the package "
              "was built for a different compiler; reconfigure it with the same toolchain as the project.")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def term_ninja_link():
    sym = rng.choice(["vj_kernel_launch", "pack_expert_scales", "parse_manifest_v2"])
    obj = rng.choice(["scorer.cpp.o", "pack.cpp.o", "loader.cpp.o"])
    user = (f"ninja fails at the link step:\n\n```\n[41/42] Linking CXX executable tools/packer\nFAILED: tools/packer\n"
            f"c++ {obj} -o tools/packer\n{obj}: in function `main':\npacker.cpp:(.text+0x2f1): undefined reference to `{sym}(int, int*)'\n"
            "collect2: error: ld returned 1 exit status\n```\nThe function is definitely defined in `kernels.cpp`.")
    answer = (f"The definition exists but is not in the link. Check that `kernels.cpp` is in the target and that the "
              f"declaration matches its signature exactly:\n\n```bash\nninja -t targets all | grep -i kernels\n"
              f"grep -n '{sym}' ../src/kernels.cpp\n```\n\nIn `CMakeLists.txt` add the file to the target's sources "
              "(or to the library it links against). A C++ linkage mismatch, for example a missing `extern \"C\"` "
              "or a different parameter list, produces exactly this undefined-reference error.")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def term_hip_arch():
    arch = rng.choice(["gfx906", "gfx90a", "gfx1100"])
    user = (f"Building a HIP kernel for {arch} errors out at compile time:\n\n```\nerror: cannot find ROCm device library "
            f"for {arch}\n    --offload-arch={arch}\nclang: error: unsupported option '--offload-arch'\n```\n"
            "The ROCm install is at /opt/rocm. Is it the toolchain or the flags?")
    answer = ("Usually both symptoms come from an old `hipcc` on `PATH`. Check which compiler you are actually calling and "
              "pass the arch explicitly:\n\n```bash\nwhich hipcc && hipcc --version\n"
              f"ls /opt/rocm/amdgcn/bitcode | grep -i {arch.replace('gfx', 'gfx')} || true\n"
              f"hipcc --offload-arch={arch} -O3 kernel.hip -o kernel\n```\n\n"
              "If the bitcode file for the target is missing, the installed ROCm does not ship device libraries for "
              f"{arch}; use a newer release or build for an architecture it supports.")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def term_systemd():
    svc = rng.choice(["inference-gateway", "metrics-agent", "calib-worker"])
    user = (f"`systemctl status {svc}` shows it restarting every few seconds:\n\n```\n"
            f"● {svc}.service - {svc}\n     Active: activating (auto-restart) (Result: exit-code) since Mon 2026-12-14 09:12:03 UTC; 2s ago\n"
            f"    Process: 4121 ExecStart=/usr/local/bin/{svc} --config /etc/{svc}.toml (code=exited, status=1/FAILURE)\n"
            f"Dec 14 09:12:03 host {svc}[4121]: config: missing key 'listen_addr'\n"
            f"Dec 14 09:12:03 host systemd[1]: {svc}.service: Start request repeated too quickly.\n```")
    answer = (f"The process exits with status 1 because its config is missing `listen_addr`, and systemd's restart "
              f"limit then stops it. Fix the config and reset the counter:\n\n```bash\n"
              f"sudo grep -n listen_addr /etc/{svc}.toml || echo 'key absent'\nsudo systemd-analyze verify {svc}.service\n"
              f"sudo systemctl reset-failed {svc}\nsudo systemctl restart {svc}\njournalctl -u {svc} -n 30 --no-pager\n```\n\n"
              "`reset-failed` clears the start-limit state. Without it, the unit refuses to start even after the "
              "config is fixed.")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def term_disk():
    user = ("The build box is out of space during a link step:\n\n```\n$ df -h /data/buildbox\nFilesystem      Size  Used Avail Use% Mounted on\n"
            "/dev/sdb1       229G  229G     0 100% /data/buildbox\n$ du -sh /data/buildbox/* | sort -h | tail -3\n"
            "12G  /data/buildbox/cache\n31G  /data/buildbox/builds\n88G  /data/buildbox/datasets\n```\nWhat can I safely delete first?")
    answer = ("Start with things that are regenerated for free. Measure before deleting:\n\n```bash\n"
              "du -sh /data/buildbox/builds/* | sort -h | tail -5\nccache -s\nccache -C\n"
              "find /data/buildbox/builds -name '*.o' -size +100M -mtime +14 -print | head\n```\n\n"
              "Object files and ccache are reproducible. Datasets and downloaded models are not: move those to "
              "another drive only after confirming the copy is complete and checksummed.")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


TERM_FNS = [term_git_rebase, term_reflog, term_bisect, term_cmake_missing, term_ninja_link, term_hip_arch,
            term_systemd, term_disk]


def domain_term_exchanges():
    out = []
    for i in range(PER_DOMAIN):
        fn = TERM_FNS[i % len(TERM_FNS)]
        out.append({"messages": fn(), "mode": "chat"})
    return out


# =========================================================================== domain 3: math (thinking)
def fr(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def math_linear2():
    a, b, c, d = (rng.choice([i for i in range(-7, 8) if i]) for _ in range(4))
    x0, y0 = rng.randint(-5, 5), rng.randint(-5, 5)
    e, f = a * x0 + b * y0, c * x0 + d * y0
    det = a * d - b * c
    if det == 0:
        return math_linear2()
    x, y = Fraction(e * d - b * f, det), Fraction(a * f - c * e, det)
    reason = (f"Solve by Cramer's rule. System: {a}x + {b}y = {e}, {c}x + {d}y = {f}.\n"
              f"Determinant D = {a}*{d} - {b}*{c} = {det}, nonzero, so the solution is unique.\n"
              f"x = (e*d - b*f)/D = ({e}*{d} - {b}*{f})/{det} = {fr(x)}.\n"
              f"y = (a*f - c*e)/D = ({a}*{f} - {c}*{e})/{det} = {fr(y)}.\nCheck the first equation: {a}*{fr(x)} + {b}*{fr(y)} = {e}.")
    content = f"x = {fr(x)}, y = {fr(y)}."
    return f"Solve the system {a}x + {b}y = {e} and {c}x + {d}y = {f}.", reason, content


def math_linear3():
    A = [[rng.randint(-4, 5) for _ in range(3)] for _ in range(3)]
    sol = [rng.randint(-3, 4) for _ in range(3)]
    bvec = [sum(A[i][j] * sol[j] for j in range(3)) for i in range(3)]
    M = [[Fraction(v) for v in A[i]] + [Fraction(bvec[i])] for i in range(3)]
    steps = []
    for col in range(3):
        piv = next((r for r in range(col, 3) if M[r][col] != 0), None)
        if piv is None:
            return math_linear3()
        M[col], M[piv] = M[piv], M[col]
        p = M[col][col]
        M[col] = [v / p for v in M[col]]
        steps.append(f"Pivot on column {col + 1}: normalize row {col + 1} by {fr(p)}.")
        for r in range(3):
            if r != col and M[r][col] != 0:
                fct = M[r][col]
                M[r] = [M[r][k] - fct * M[col][k] for k in range(4)]
                steps.append(f"Eliminate column {col + 1} from row {r + 1}.")
    xs = [M[i][3] for i in range(3)]
    assert xs == [Fraction(v) for v in sol]
    system = "\n".join(f"{A[i][0]}x + {A[i][1]}y + {A[i][2]}z = {bvec[i]}" for i in range(3))
    reason = "Gauss-Jordan elimination on the augmented matrix.\n" + "\n".join(steps) + f"\nBack-substitution gives x={sol[0]}, y={sol[1]}, z={sol[2]}."
    content = f"x = {sol[0]}, y = {sol[1]}, z = {sol[2]}."
    return f"Solve the system:\n{system}", reason, content


def _poly_mul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return out


def _poly_str(c):
    terms = []
    for k in range(len(c) - 1, -1, -1):
        if c[k] == 0:
            continue
        mag = abs(c[k])
        coef = "" if mag == 1 and k > 0 else str(mag)
        var = "" if k == 0 else ("x" if k == 1 else f"x^{k}")
        sign = "-" if c[k] < 0 else "+"
        terms.append((sign, coef + var))
    if not terms:
        return "0"
    s = ("-" if terms[0][0] == "-" else "") + terms[0][1]
    for sign, t in terms[1:]:
        s += f" {sign} {t}"
    return s


def math_product_rule():
    p = [rng.randint(-4, 4) for _ in range(rng.randint(2, 3))]
    q = [rng.randint(-4, 4) for _ in range(rng.randint(2, 3))]
    if p[-1] == 0 or q[-1] == 0:
        return math_product_rule()
    dp = [k * p[k] for k in range(1, len(p))]
    dq = [k * q[k] for k in range(1, len(q))]
    a = _poly_mul(dp, q)
    b = _poly_mul(p, dq)
    n = max(len(a), len(b))
    fp = [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]
    reason = (f"p(x) = {_poly_str(p)}, q(x) = {_poly_str(q)}.\nProduct rule: (pq)' = p'q + pq'.\n"
              f"p'(x) = {_poly_str(dp)}, q'(x) = {_poly_str(dq)}.\n"
              f"p'q = {_poly_str(a)}, pq' = {_poly_str(b)}.\nAdd coefficient by coefficient.")
    content = f"f'(x) = {_poly_str(fp)}."
    return f"Differentiate f(x) = ({_poly_str(p)})({_poly_str(q)}) using the product rule.", reason, content


def math_definite_integral():
    c = [rng.randint(-5, 6) for _ in range(rng.randint(3, 4))]
    a, b = rng.randint(-2, 0), rng.randint(1, 3)
    anti = [Fraction(0)] * (len(c) + 1)
    for k, v in enumerate(c):
        anti[k + 1] = Fraction(v, k + 1)
    def F(x):
        return sum(anti[k] * Fraction(x) ** k for k in range(len(anti)))
    val = F(b) - F(a)
    reason = (f"Integrand: {_poly_str(c)}. Antiderivative F(x) = " +
              " + ".join(f"({fr(anti[k])})x^{k}" for k in range(1, len(anti)) if anti[k] != 0) +
              f".\nF({b}) = {fr(F(b))}, F({a}) = {fr(F(a))}.\nIntegral = F({b}) - F({a}) = {fr(val)}.")
    content = f"The integral from {a} to {b} equals {fr(val)}."
    return f"Evaluate the definite integral of {_poly_str(c)} from {a} to {b}.", reason, content


def math_comb():
    n, k, s = rng.randint(8, 14), rng.randint(3, 5), rng.randint(2, 4)
    ans = math.comb(n, k) - math.comb(n - s, k)
    reason = (f"Choose {k} items from {n}, where {s} specific items must be included at least once.\n"
              f"Complement counting: all subsets C({n},{k}) = {math.comb(n, k)}.\n"
              f"Subsets with none of the {s} special items: C({n - s},{k}) = {math.comb(n - s, k)}.\n"
              f"Difference: {math.comb(n, k)} - {math.comb(n - s, k)} = {ans}.")
    return f"In how many ways can you choose {k} items from {n} so that at least one of {s} specific items is included?", reason, f"{ans} ways."


def math_eigen():
    while True:
        a, b, c, d = (rng.randint(-4, 5) for _ in range(4))
        T, D = a + d, a * d - b * c
        disc = T * T - 4 * D
        r = math.isqrt(disc) if disc >= 0 else -1
        if disc >= 0 and r * r == disc and (T + r) % 2 == 0:
            break
    l1, l2 = Fraction(T + r, 2), Fraction(T - r, 2)
    reason = (f"Matrix [[{a}, {b}], [{c}, {d}]]: trace = {T}, determinant = {D}.\n"
              f"Characteristic polynomial: lambda^2 - {T} lambda + {D}.\n"
              f"Discriminant = {T}^2 - 4*{D} = {disc} = {r}^2, a perfect square, so both roots are rational.\n"
              f"lambda = ({T} +/- {r})/2 gives {fr(l1)} and {fr(l2)}.")
    return f"Find the eigenvalues of the matrix [[{a}, {b}], [{c}, {d}]].", reason, f"The eigenvalues are {fr(l1)} and {fr(l2)}."


def math_dice():
    t = rng.randint(7, 11)
    fav = sum(1 for i in range(1, 7) for j in range(1, 7) if i + j >= t)
    p = Fraction(fav, 36)
    reason = (f"Two fair six-sided dice give 36 equally likely ordered outcomes.\n"
              f"Count outcomes with sum >= {t}: {fav} of them.\nProbability = {fav}/36 = {fr(p)}.")
    return f"Two fair six-sided dice are rolled. What is the probability that the sum is at least {t}?", reason, f"The probability is {fr(p)}."


def math_induction():
    m = rng.randint(4, 9)
    reason = (f"Claim: 1 + 3 + 5 + ... + (2n-1) = n^2 for all n >= 1.\nBase case n = 1: LHS = 1 = 1^2.\n"
              f"Inductive step: assume the claim for n = k, so the sum of the first k odd numbers is k^2.\n"
              f"For n = k+1, add the next odd number 2(k+1)-1 = 2k+1: k^2 + 2k + 1 = (k+1)^2.\n"
              f"Numerical check at n = {m}: sum = {sum(2 * i - 1 for i in range(1, m + 1))} = {m}^2 = {m * m}.")
    return "Prove that the sum of the first n odd numbers equals n^2.", reason, "The proof by induction is complete: base case holds, and the step from k to k+1 adds 2k+1, which turns k^2 into (k+1)^2."


MATH_FNS = [math_linear2, math_linear3, math_product_rule, math_definite_integral, math_comb, math_eigen, math_dice, math_induction]


def domain_math_exchanges():
    out = []
    for i in range(PER_DOMAIN):
        q, reason, content = MATH_FNS[i % len(MATH_FNS)]()
        out.append({"messages": [{"role": "user", "content": q},
                                 {"role": "assistant", "content": content, "reasoning_content": reason}],
                    "mode": "thinking"})
    return out


# =========================================================================== domain 4: tools / JSON
TOOLS = {
    "get_weather": ({"description": "Get current weather for a city.",
                     "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                    "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}),
    "get_stock_quote": ({"description": "Get the latest quote for a ticker symbol.",
                         "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}},
                                        "required": ["symbol"]}}),
    "search_news": ({"description": "Search news headlines.",
                     "parameters": {"type": "object", "properties": {"query": {"type": "string"},
                                    "limit": {"type": "integer"}}, "required": ["query"]}}),
    "create_calendar_event": ({"description": "Create a calendar event.",
                               "parameters": {"type": "object", "properties": {"title": {"type": "string"},
                               "start_iso": {"type": "string"}, "end_iso": {"type": "string"},
                               "attendees": {"type": "array", "items": {"type": "string"}}},
                               "required": ["title", "start_iso", "end_iso"]}}),
    "query_orders": ({"description": "List orders for a customer.",
                      "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"},
                      "status": {"type": "string", "enum": ["open", "shipped", "cancelled"]},
                      "limit": {"type": "integer"}}, "required": ["customer_id"]}}),
    "read_file": ({"description": "Read lines of a text file.",
                   "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                   "max_lines": {"type": "integer"}}, "required": ["path"]}}),
    "translate_text": ({"description": "Translate text into a target language.",
                        "parameters": {"type": "object", "properties": {"text": {"type": "string"},
                        "target_lang": {"type": "string"}}, "required": ["text", "target_lang"]}}),
}


def tools_schema(names):
    return [{"type": "function", "function": {"name": n, **TOOLS[n]}} for n in dict.fromkeys(names)]


def fake_result(fname, args):
    if fname == "get_weather":
        return {"city": args["city"], "temp": rng.randint(-5, 34), "unit": args.get("unit", "c"), "sky": rng.choice(["clear", "rain", "overcast"])}
    if fname == "get_stock_quote":
        return {"symbol": args["symbol"], "price": round(rng.uniform(20, 900), 2), "change_pct": round(rng.uniform(-4, 4), 2)}
    if fname == "search_news":
        return {"results": [{"title": f"{args['query']} update {i}", "source": rng.choice(["Wire A", "Daily B"])} for i in range(min(args.get("limit", 2), 3))]}
    if fname == "create_calendar_event":
        return {"event_id": f"ev_{rng.randint(1000, 9999)}", "status": "created"}
    if fname == "query_orders":
        return {"orders": [{"id": f"o{rng.randint(100, 999)}", "status": args.get("status", "open"), "total": round(rng.uniform(9, 400), 2)} for _ in range(2)]}
    if fname == "read_file":
        return {"lines": [f"line {i}: value={rng.randint(0, 99)}" for i in range(3)]}
    if fname == "translate_text":
        return {"translated": f"[{args['target_lang']}] {args['text'][:40]}"}
    return {}


def tool_exchange(names_pool, user_text, calls):
    tool_names = names_pool
    msgs = [{"role": "user", "content": user_text}]
    tc = []
    results = []
    for i, (fname, args) in enumerate(calls):
        cid = f"call_{rng.randint(10000, 99999)}_{i}"
        tc.append({"id": cid, "type": "function", "function": {"name": fname, "arguments": json.dumps(args, ensure_ascii=False)}})
        results.append((cid, fake_result(fname, args)))
    msgs.append({"role": "assistant", "content": "", "tool_calls": tc})
    for cid, res in results:
        msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(res, ensure_ascii=False)})
    return msgs, results, tool_names


def json_parallel_calls():
    pool = rng.sample(list(TOOLS), 4)
    city = rng.choice(["Lisbon", "Osaka", "Denver", "Nairobi"])
    sym = rng.choice(["ASML", "NVDA", "TSM", "AMD"])
    calls = [("get_weather", {"city": city, "unit": "c"}), ("get_stock_quote", {"symbol": sym})]
    user = f"What's the weather in {city} in Celsius, and what is {sym} trading at right now? Do both at once."
    msgs, results, _ = tool_exchange(pool, user, calls)
    w, s = results[0][1], results[1][1]
    final = (f"It is {w['temp']} °C in {city} with {w['sky']} skies. {sym} is at {s['price']} "
             f"({'+' if s['change_pct'] >= 0 else ''}{s['change_pct']} % today).")
    msgs.append({"role": "assistant", "content": final})
    return msgs, tools_schema(pool + ["get_weather", "get_stock_quote"])


def json_calendar_news():
    title = rng.choice(["Model review", "Calibration sync", "Pack retro"])
    calls = [("search_news", {"query": "mixture of experts", "limit": 2}),
             ("create_calendar_event", {"title": title, "start_iso": "2026-12-15T10:00:00Z",
                                        "end_iso": "2026-12-15T10:30:00Z", "attendees": ["<email>"]})]
    user = f"Create a 30-minute event called '{title}' for tomorrow 10:00 UTC and find me two news items on mixture of experts."
    msgs, results, _ = tool_exchange(list(TOOLS), user, calls)
    news = results[0][1]["results"]
    final = (f"Created '{title}' for 2026-12-15 10:00-10:30 UTC (event {results[1][1]['event_id']}). "
             f"Top headlines: \"{news[0]['title']}\" ({news[0]['source']}), \"{news[1]['title']}\" ({news[1]['source']}).")
    msgs.append({"role": "assistant", "content": final})
    return msgs, tools_schema(["search_news", "create_calendar_event", "get_weather"])


def json_orders_sum():
    cid = f"C{rng.randint(1000, 9999)}"
    calls = [("query_orders", {"customer_id": cid, "status": "open", "limit": 5})]
    user = f"How much is customer {cid} still waiting on in open orders?"
    msgs, results, _ = tool_exchange(list(TOOLS), user, calls)
    orders = results[0][1]["orders"]
    total = round(sum(o["total"] for o in orders), 2)
    msgs.append({"role": "assistant", "content": f"Customer {cid} has {len(orders)} open orders totalling {total:.2f}."})
    return msgs, tools_schema(["query_orders"])


def json_retry_after_error():
    fname, args = "translate_text", {"text": "Calibration corpus ready", "target_lang": "de"}
    cid1, cid2 = f"call_{rng.randint(10000, 99999)}_a", f"call_{rng.randint(10000, 99999)}_b"
    user = "Translate 'Calibration corpus ready' to German."
    msgs = [{"role": "user", "content": user},
            {"role": "assistant", "content": "", "tool_calls": [{"id": cid1, "type": "function", "function": {"name": fname, "arguments": json.dumps({"text": args["text"], "target_lang": "German"})}}]},
            {"role": "tool", "tool_call_id": cid1, "content": json.dumps({"error": "invalid target_lang, expected ISO 639-1 code"})},
            {"role": "assistant", "content": "", "tool_calls": [{"id": cid2, "type": "function", "function": {"name": fname, "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": cid2, "content": json.dumps({"translated": "Kalibrierungskorpus bereit"})},
            {"role": "assistant", "content": "German: \"Kalibrierungskorpus bereit\" (the first call failed because the language code must be ISO 639-1, so I retried with `de`)."}]
    return msgs, tools_schema(["translate_text"])


def json_extract_invoice():
    vendor = rng.choice(["Northwind Parts GmbH", "Acme Cable Ltd", "Blue Harbor Supplies"])
    inv = f"INV-{rng.randint(2000, 9999)}"
    items = [(rng.choice(["M8 bolt box", "Fiber patch 3m", "Sensor kit", "Torque driver"]), rng.randint(1, 9), rng.randint(3, 80)) for _ in range(3)]
    lines = "\n".join(f"  {n} x {q} @ {p:.2f}" for n, q, p in items)
    total = round(sum(q * p for _, q, p in items) * 1.19, 2)
    text = f"Invoice {inv} from {vendor}, dated 2026-12-0{rng.randint(1, 9)}.\nItems:\n{lines}\nVAT 19%. Total due: {total:.2f} EUR."
    user = f"Extract this invoice into JSON with keys vendor, invoice_id, items (name, qty, unit_price), total_eur.\n\n{text}"
    obj = {"vendor": vendor, "invoice_id": inv,
           "items": [{"name": n, "qty": q, "unit_price": p} for n, q, p in items], "total_eur": total}
    return [{"role": "user", "content": user}, {"role": "assistant", "content": "```json\n" + json.dumps(obj, indent=2, ensure_ascii=False) + "\n```"}], None


def json_plan():
    goal = rng.choice(["Ship the calibration corpus", "Set up nightly scoring", "Clean up stale build artifacts"])
    plan = {"goal": goal, "steps": [
        {"id": 1, "action": "inventory", "tool": "read_file", "args": {"path": "manifest.json"}, "depends_on": []},
        {"id": 2, "action": "score", "tool": "search_news", "args": {"query": "routing", "limit": 1}, "depends_on": [1]},
        {"id": 3, "action": "report", "tool": "create_calendar_event", "args": {"title": "Review", "start_iso": "2026-12-16T09:00:00Z", "end_iso": "2026-12-16T09:30:00Z"}, "depends_on": [2]}]}
    user = f"Plan this goal as ordered JSON steps with dependencies, using only these tools: read_file, search_news, create_calendar_event. Goal: {goal}."
    return [{"role": "user", "content": user}, {"role": "assistant", "content": "```json\n" + json.dumps(plan, indent=2) + "\n```"}], tools_schema(["read_file", "search_news", "create_calendar_event"])


def domain_json_exchanges():
    out = []
    builders = [json_parallel_calls, json_calendar_news, json_orders_sum, json_retry_after_error, json_extract_invoice, json_plan]
    for i in range(PER_DOMAIN):
        b = builders[i % len(builders)]
        res = b()
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], list) and res[0] and isinstance(res[0][0], dict):
            msgs, tools = res
        else:
            msgs, tools = res
        out.append({"messages": msgs, "tools": tools, "mode": "chat"})
    return out


# =========================================================================== domain 5: prose / multilingual
PARAS = [
    "Rivers carry sediment from highlands to the sea, and along the way they shape valleys, deltas, and floodplains. When a river slows, it drops the heavier particles first, which is why deltas form where rivers meet calm water. Engineers who build dams or dredge channels must account for these long-term patterns, because small changes upstream can alter coastlines hundreds of kilometres away.",
    "Remote teams often struggle with unclear ownership. A useful habit is to write a short decision record for every choice that affects more than one person, listing the context, the options considered, and the reason for the final pick. Such records make it easier for newcomers to understand why things are the way they are, and they reduce the number of meetings needed to revisit settled questions.",
    "Antibiotics target structures or processes that bacteria have but human cells lack, such as cell walls or specific ribosomal machinery. Resistance develops when bacteria acquire mutations or genes that neutralise the drug. Using antibiotics only when prescribed, and completing the course, reduces selective pressure and helps keep existing treatments effective.",
    "A city's public transport network works best when frequent services connect dense neighbourhoods. Long waiting times discourage riders, so reliability matters as much as speed. Dedicated bus lanes, simple route maps, and transfers that do not require paying twice all make the system easier to use for people who do not own a car.",
    "Compound interest grows savings faster than simple interest because each period's earnings are added to the principal and then earn returns themselves. The effect is modest over a few months but substantial over decades. Starting early therefore matters more than the exact rate of return for many long-term goals.",
    "Good documentation answers the questions a reader is likely to ask: what the system does, how to run it, what can go wrong, and who to contact. Examples are especially valuable because they show a working path through the system. Documentation should be kept close to the code so that changes to behaviour and text are reviewed together.",
    "Photosynthesis converts light energy into chemical energy stored in sugars. Chlorophyll absorbs mostly blue and red light, reflecting green, which is why most leaves look green. The process has a light-dependent stage that produces ATP and NADPH and a light-independent stage that uses them to fix carbon dioxide.",
    "Lakes stratify in summer when warm water stays near the surface and cold, dense water sinks to the bottom. This layering limits the mixing of oxygen and nutrients. In autumn, cooling surface water becomes denser and the lake overturns, redistributing oxygen and nutrients throughout the water column.",
]
EXPLAIN = [
    ("a hash table", "A hash table stores key-value pairs in an array of buckets. A hash function turns each key into a bucket index, so lookups usually take constant time. When two keys land in the same bucket, a collision strategy such as chaining or open addressing resolves it."),
    ("backpropagation", "Backpropagation computes how much each weight in a neural network contributed to the error. It applies the chain rule backwards from the output layer, reusing intermediate results, so one forward pass and one backward pass give the gradient for every parameter."),
    ("a mutex", "A mutex is a lock that only one thread can hold at a time. A thread acquires it before touching shared data and releases it afterwards, which prevents two threads from changing the same data at once."),
    ("inflation", "Inflation is the steady rise in the general price level, which means each unit of money buys less over time. Moderate inflation is common in growing economies, while very high inflation erodes savings quickly."),
    ("DNS", "DNS translates human-readable names such as example.org into the IP addresses computers use to connect. Resolvers cache answers for a time-to-live period, which is why a changed record can take a while to appear everywhere."),
    ("a p-value", "A p-value is the probability of seeing data at least as extreme as the observed data if the null hypothesis were true. It is not the probability that the null hypothesis is true, and a small p-value does not by itself measure how large or important an effect is."),
]
TRANSLATE = [
    ("The meeting has been moved to Thursday afternoon because the room is being repainted.",
     {"German": "Das Meeting wurde auf Donnerstagnachmittag verschoben, weil der Raum gestrichen wird.",
      "French": "La réunion a été déplacée à jeudi après-midi car la salle est en cours de peinture.",
      "Spanish": "La reunión se ha trasladado al jueves por la tarde porque están pintando la sala.",
      "Japanese": "会議は部屋の塗装のため、木曜日の午後に変更になりました。",
      "Chinese": "由于会议室正在重新粉刷，会议已改到周四下午。"}),
    ("Please save your work before you close the application, since unsaved changes will be lost.",
     {"German": "Bitte speichern Sie Ihre Arbeit, bevor Sie die Anwendung schließen, da nicht gespeicherte Änderungen verloren gehen.",
      "French": "Veuillez enregistrer votre travail avant de fermer l'application, car les modifications non enregistrées seront perdues.",
      "Spanish": "Guarde su trabajo antes de cerrar la aplicación, ya que los cambios no guardados se perderán.",
      "Japanese": "アプリを閉じる前に作業を保存してください。保存されていない変更は失われます。",
      "Chinese": "关闭应用前请先保存工作，否则未保存的更改将会丢失。"}),
    ("The bridge will be closed for inspection from Monday to Wednesday, so drivers should use the ring road.",
     {"German": "Die Brücke wird von Montag bis Mittwoch zur Prüfung gesperrt, daher sollten Autofahrer die Umgehungsstraße nutzen.",
      "French": "Le pont sera fermé à la circulation du lundi au mercredi pour inspection ; les conducteurs doivent emprunter le périphérique.",
      "Spanish": "El puente estará cerrado para inspección de lunes a miércoles, así que los conductores deben usar la vía de circunvalación.",
      "Japanese": "橋は点検のため月曜から水曜まで閉鎖されるため、運転者は環状道路を利用してください。",
      "Chinese": "大桥将于周一至周三因检修关闭，驾驶人请改走环城道路。"}),
]
import re as _re  # noqa: E402


def _sentences(p):
    return [s.strip() for s in _re.split(r"(?<=[.!?])\s+", p) if s.strip()]


def _trim_words(s, n):
    w = s.split()
    return " ".join(w[:n]).rstrip(",;:") + ("." if len(w) > n else "")


MULTI_PARAS = [
    ("German", "Summarize this in two sentences, in German:",
     "Flüsse transportieren Sedimente von den Hochländern bis ins Meer und formen dabei Täler und Deltas. Wo ein Fluss langsamer wird, lagert er zuerst die schweren Partikel ab. Ingenieure müssen diese langfristigen Muster bei Staudämmen und Baggerarbeiten berücksichtigen."),
    ("French", "Résume ce texte en deux phrases, en français :",
     "Les rivières transportent des sédiments depuis les hautes terres jusqu'à la mer et façonnent vallées et deltas. Lorsque le courant ralentit, les particules les plus lourdes se déposent en premier. Les ingénieurs doivent tenir compte de ces dynamiques lorsqu'ils construisent des barrages."),
    ("Spanish", "Resume este texto en dos frases, en español:",
     "Los ríos arrastran sedimentos desde las tierras altas hasta el mar y van modelando valles y deltas. Cuando la corriente se frena, depositan primero las partículas más pesadas. Los ingenieros que construyen presas deben tener en cuenta estos patrones a largo plazo."),
    ("Japanese", "このテキストを日本語で2文に要約してください：",
     "川は高地から海まで土砂を運び、谷や三角州を形作ります。流れが緩やかになると、まず重い粒子が沈殿します。ダムを建設する技術者は、こうした長期的な変化を考慮しなければなりません。"),
    ("Chinese", "请用中文两句话概括下面这段文字：",
     "河流把泥沙从高地搬运到大海，并塑造了山谷与三角洲。流速减慢时，较重的颗粒会先沉积下来。修建水坝的工程师必须考虑这些长期变化规律。"),
]


def prose_summary():
    if rng.random() < 0.5:
        lang, instr, text = rng.choice(MULTI_PARAS)
        ss = _sentences(text)
        return [{"role": "user", "content": f"{instr}\n\n{text}"}, {"role": "assistant", "content": " ".join(ss[:2])}]
    p = rng.choice(PARAS)
    ss = _sentences(p)
    user = f"Summarize this in two sentences:\n\n{p}"
    return [{"role": "user", "content": user}, {"role": "assistant", "content": " ".join(ss[:2])}]


def prose_bullets():
    p = rng.choice(PARAS)
    ss = _sentences(p)
    user = f"Give exactly three bullet points, each under twelve words, capturing the key ideas:\n\n{p}"
    answer = "\n".join(f"- {_trim_words(s, 11)}" for s in ss[:3])
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def prose_explain():
    topic, text = rng.choice(EXPLAIN)
    user = f"Explain {topic} to someone with no programming or statistics background, in one short paragraph."
    return [{"role": "user", "content": user}, {"role": "assistant", "content": text}]


def prose_translate():
    en, tr = rng.choice(TRANSLATE)
    lang = rng.choice(list(tr))
    user = f"Translate into {lang}: \"{en}\""
    return [{"role": "user", "content": user}, {"role": "assistant", "content": tr[lang]}]


def prose_email():
    name = rng.choice(["Dana", "Mateus", "Yuki", "Priya", "Lena"])
    date = rng.choice(["Tuesday, 15 December", "Thursday, 17 December", "Monday, 21 December"])
    item = rng.choice(["the calibration report", "the router benchmark", "the storage migration plan"])
    user = f"Write a three-sentence email to {name} asking for a review of {item} by {date}. Keep the tone friendly and direct."
    answer = (f"Hi {name},\n\nCould you review {item} by {date}? The main open question is whether the routing "
              f"numbers hold on the full model, and your view there would help a lot. Thanks in advance, and tell me if "
              f"that date is a problem.")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def prose_formal_rewrite():
    p = rng.choice(PARAS)
    ss = _sentences(p)
    user = f"Rewrite the first sentence in a more formal register, keeping the meaning:\n\n{ss[0]}"
    answer = ss[0].replace("We ", "It is ").replace("can't", "cannot").replace("don't", "do not")
    if answer == ss[0]:
        answer = "Formally: " + ss[0]
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


PROSE_FNS = [prose_summary, prose_bullets, prose_explain, prose_translate, prose_email, prose_formal_rewrite]


def domain_prose_exchanges():
    out = []
    for i in range(PER_DOMAIN):
        msgs = PROSE_FNS[i % len(PROSE_FNS)]()
        out.append({"messages": msgs, "mode": "chat"})
    return out


# =========================================================================== assembly
SYSTEMS = ["You are a helpful assistant.", "You are a careful engineering assistant. Be precise and concise.",
           "Answer in the user's language."]


def exchange_to_conv(domain_idx, ex, idx, multi_with=None):
    msgs = [dict(m) for m in ex["messages"]]
    tools = ex.get("tools")
    mode = ex["mode"]
    if multi_with is not None:
        for partner in multi_with:  # chained follow-ups: each partner adds one more user/assistant turn
            msgs = msgs + [dict(m) for m in partner["messages"] if m["role"] != "system"]
            tools = tools or partner.get("tools")
        mode = "thinking" if domain_idx == 2 else mode
    if rng.random() < 0.35 and domain_idx != 3:
        msgs = [{"role": "system", "content": rng.choice(SYSTEMS)}] + msgs
    if tools:
        if msgs and msgs[0]["role"] == "system":
            msgs[0] = dict(msgs[0], tools=tools)
        else:
            msgs = [{"role": "system", "content": "You are a helpful assistant with tools.", "tools": tools}] + msgs
    return {"id": f"{DOMAINS[domain_idx][:6]}-{idx:03d}", "domain": DOMAINS[domain_idx], "domain_id": domain_idx,
            "thinking_mode": mode, "messages": msgs}


def build():
    tok = Tokenizer.from_file(TOKENIZER)

    class Wrap:
        backend_tokenizer = tok

    builders = [domain_repo_exchanges, domain_term_exchanges, domain_math_exchanges, domain_json_exchanges, domain_prose_exchanges]
    convs = []
    counter = 0
    for d, build_fn in enumerate(builders):
        exs = build_fn()
        singles, multis = exs[: PER_DOMAIN - MULTI_PER_DOMAIN], exs[PER_DOMAIN - MULTI_PER_DOMAIN:]
        for ex in singles:
            counter += 1
            convs.append(exchange_to_conv(d, ex, counter))
        for j, ex in enumerate(multis):
            counter += 1
            # math and prose are short per turn, so their chains run longer to keep token shares near 20%
            n_partners = 4 if d in (2, 4) else 2
            partners = [singles[(j + 5 * k) % len(singles)] for k in range(n_partners)]
            convs.append(exchange_to_conv(d, ex, counter, multi_with=partners))

    all_ids = []
    domain_ids = []
    rows = []
    cursor = 0
    for c in convs:
        mode = c["thinking_mode"]
        msgs = c["messages"]
        prompt = E.encode_messages(msgs, thinking_mode=mode)
        ids = E.tokenize_prompt(prompt, Wrap())
        rec = dict(c)
        rec.update({"prompt": str(prompt), "token_start": cursor, "token_len": len(ids),
                    "turns": sum(1 for m in msgs if m["role"] == "user")})
        rows.append(rec)
        all_ids.extend(ids)
        domain_ids.extend([c["domain_id"]] * len(ids))
        cursor += len(ids)

    tokens = np.asarray(all_ids, dtype=np.int32)
    dom = np.asarray(domain_ids, dtype=np.uint8)
    assert tokens.max() < 129280 and tokens.min() >= 0

    with open(os.path.join(WORK, "calib_ds41_5domain.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.save(os.path.join(WORK, "calib_tokens.npy"), tokens)
    np.save(os.path.join(WORK, "calib_domains.npy"), dom)

    per_dom = {}
    for name in DOMAINS:
        sel = [r for r in rows if r["domain"] == name]
        per_dom[name] = {"conversations": len(sel), "multi_turn": sum(1 for r in sel if r["turns"] > 1),
                         "tokens": int(sum(r["token_len"] for r in sel)),
                         "thinking_mode": sorted({r["thinking_mode"] for r in sel})}
    meta = {"seed": SEED, "tokenizer": "deepseek-v4.1-flash-1214 tokenizer.json", "template": "encoding.py (sha256 bd194ea0...)",
            "total_conversations": len(rows), "total_tokens": int(tokens.size),
            "unique_token_ids": int(np.unique(tokens).size), "vocab_size": 129280,
            "per_domain": per_dom}
    with open(os.path.join(WORK, "calib_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    build()
