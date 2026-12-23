#!/usr/bin/env python3
"""Read-only static code-lineage auditor for VegaJet (CPU, Python stdlib only).

Builds code_map.json:  ENV_FLAG -> C++ guard -> token_fields() allowlist -> dispatch site -> .hsaco -> bench arm

    static_lineage_auditor.py [--repo R] [--bench B] [--lanes-root L] [--contract C] [--out code_map.json]
                              [--lint-bench] [--strict-history] [--pretty]

--lint-bench runs the deterministic linter and sets the exit code:
    (a) any speed arm in the bench script with an enabled *_TRACE / *_MRI flag
    (b) any flag without a C++ guard, any contracted kernel without a host dispatch site, without an
        installed .hsaco carrying its symbol, or whose token_fields() tag is not allowlisted
    (c) protected W28-W33 .hsaco hash drift against build-gpu/hsaco/SHA256SUMS (and manifest staleness)
Exit codes: 0 clean, 1 usage/input error, 2 lint violations.

Nothing is executed: the bench script is evaluated through its AST (literals, dict(...), str(...), Path
joins, module-level names); C++ is lexed with comments stripped; .hsaco files are parsed as ELF64 with the
AMDGPU msgpack metadata note. No file outside --out is ever written.
"""
from __future__ import annotations

import argparse
import ast
import bisect
import glob
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

SWARM = Path(__import__("os").environ.get("VJ_SWARM_ROOT", __import__("os").path.expanduser("~/.local/state/vegajet-ds41")))
DEFAULT_REPO = SWARM / "repo"
DEFAULT_BENCH = SWARM / "s3_lanes_w36" / "run_w36_global_bench.py"
DEFAULT_CONTRACT = Path(__file__).resolve().parent / "lineage_contract.json"
SCHEMA = "vj-code-map/1"

HOST_DIRS = ("core", "cli", "backends", "include", "ops")
HOST_EXT = {".cpp", ".cc", ".hpp", ".h", ".inc"}
DEVICE_EXT = {".hip", ".hiph"}
PROTECTED_WAVES = ("w28", "w29", "w30", "w31", "w32", "w33")
ENV_RE = re.compile(r"^(?:VJ|VEGAJET)_[A-Z0-9_]+$")
INSTRUMENTATION_FLAG = re.compile(r"_(TRACE|MRI)$")
ENV_OFF_VALUES = {"", "0", "off", "false", "no"}
TOKEN_RE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)
IDENT_RE = re.compile(r"[A-Za-z_]\w*")
# NAME = "lit"   NAME[] = {"a", "b"}   NAME = {"a"}   (constexpr/const char* declarations)
DECL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*(?:\[\s*\w*\s*\])?\s*=\s*\{?\s*(?=\")")
FUNC_RE = re.compile(r"\bconst\s+char\s*\*\s*([A-Za-z_]\w*)\s*\([^;{)]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{")
WRAP_RE = re.compile(r"([A-Za-z_][\w:]*)\s*\(\s*(?:[A-Za-z_]\w*\s*,\s*)?$")


def _off(v: Any) -> bool:
    return v is None or str(v).strip().lower() in ENV_OFF_VALUES


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================================
# C++ lexing
# =============================================================================================
class CxxFile:
    __slots__ = ("rel", "code", "literals", "nl", "host")

    def __init__(self, rel: str, text: str, host: bool):
        self.rel, self.host = rel, host
        self.nl = [i for i, c in enumerate(text) if c == "\n"]
        self.literals: list[tuple[int, str]] = []  # (offset, content)
        out, last = [], 0
        for m in TOKEN_RE.finditer(text):
            tok = m.group(0)
            out.append(text[last:m.start()])
            if tok[0] == "/":  # comment -> keep newlines only
                out.append(re.sub(r"[^\n]", " ", tok))
            elif tok[0] == '"':
                self.literals.append((m.start(), tok[1:-1]))
                out.append('"' + " " * (len(tok) - 2) + '"')
            else:
                out.append(" " * len(tok))
            last = m.end()
        out.append(text[last:])
        self.code = "".join(out)  # comments and literal contents blanked; offsets preserved

    def line(self, off: int) -> int:
        return bisect.bisect_left(self.nl, off) + 1

    def line_text(self, off: int) -> str:
        i = bisect.bisect_left(self.nl, off)
        start = self.nl[i - 1] + 1 if i > 0 else 0
        end = self.nl[i] if i < len(self.nl) else len(self.code)
        return self.code[start:end]


def _brace_body(code: str, open_idx: int) -> tuple[int, int]:
    depth = 0
    for i in range(open_idx, len(code)):
        c = code[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return open_idx, i
    return open_idx, len(code)


class CxxIndex:
    def __init__(self, repo: Path):
        self.repo = repo
        self.files: list[CxxFile] = []
        for d in HOST_DIRS:
            base = repo / d
            if not base.is_dir():
                continue
            for p in sorted(base.rglob("*")):
                if p.suffix in HOST_EXT | DEVICE_EXT and p.is_file() and not p.is_symlink():
                    text = p.read_text(encoding="utf-8", errors="replace")
                    self.files.append(CxxFile(p.relative_to(repo).as_posix(), text, p.suffix in HOST_EXT))
        self.lit_sites: dict[str, list[tuple[CxxFile, int]]] = {}
        self.aliases: dict[str, set[str]] = {}         # identifier -> literal values it carries
        self.alias_decl: dict[str, list[tuple[str, int]]] = {}
        self.decl_lines: set[tuple[str, int]] = set()
        for f in self.files:
            for off, lit in f.literals:
                self.lit_sites.setdefault(lit, []).append((f, off))
            self._declarations(f)
        self._functions()
        self.ident_sites: dict[str, list[tuple[CxxFile, int]]] = {}
        names = set(self.aliases)
        for f in self.files:
            for m in IDENT_RE.finditer(f.code):
                if m.group(0) in names:
                    self.ident_sites.setdefault(m.group(0), []).append((f, m.start()))

    def _literals_between(self, f: CxxFile, start: int, end: int) -> list[str]:
        i = bisect.bisect_left(f.literals, (start, ""))
        out = []
        while i < len(f.literals) and f.literals[i][0] < end:
            out.append(f.literals[i][1])
            i += 1
        return out

    def _declarations(self, f: CxxFile) -> None:
        for m in DECL_RE.finditer(f.code):
            end = f.code.find(";", m.end())
            end = len(f.code) if end < 0 else end
            lits = self._literals_between(f, m.end() - 1, end)
            if not lits:
                continue
            name = m.group(1)
            self.aliases.setdefault(name, set()).update(lits)
            ln = f.line(m.start())
            self.alias_decl.setdefault(name, []).append((f.rel, ln))
            for k in range(ln, f.line(end) + 1):
                self.decl_lines.add((f.rel, k))

    def _functions(self) -> None:
        """const char* NAME(...) { ... }  whose body returns literals or known aliases -> alias NAME."""
        for _ in range(2):  # two rounds resolve function -> constant -> literal chains
            for f in self.files:
                for m in FUNC_RE.finditer(f.code):
                    a, b = _brace_body(f.code, m.end() - 1)
                    vals = set(self._literals_between(f, a, b))
                    for idm in IDENT_RE.finditer(f.code, a, b):
                        vals |= self.aliases.get(idm.group(0), set()) if idm.group(0) != m.group(1) else set()
                    if vals:
                        name = m.group(1)
                        before = len(self.aliases.get(name, ()))
                        self.aliases.setdefault(name, set()).update(vals)
                        if before == 0:
                            ln = f.line(m.start())
                            self.alias_decl.setdefault(name, []).append((f.rel, ln))
                            for k in range(ln, f.line(b) + 1):
                                self.decl_lines.add((f.rel, k))

    def names_for(self, literal: str) -> set[str]:
        return {n for n, vals in self.aliases.items() if literal in vals}

    def sites(self, literal: str, host_only: bool = True, skip_decl: bool = True) -> list[dict[str, Any]]:
        """Every reference to `literal`: the literal itself, or any identifier that carries it."""
        seen, out = set(), []
        refs = [(f, off, None) for f, off in self.lit_sites.get(literal, [])]
        for n in sorted(self.names_for(literal)):
            refs += [(f, off, n) for f, off in self.ident_sites.get(n, [])]
        for f, off, via in refs:
            if host_only and not f.host:
                continue
            ln = f.line(off)
            if skip_decl and (f.rel, ln) in self.decl_lines:
                continue
            key = (f.rel, ln)
            if key in seen:
                continue
            seen.add(key)
            out.append({"file": f.rel, "line": ln, "via": via or "literal",
                        "code": f.line_text(off).strip()[:200]})
        return sorted(out, key=lambda s: (s["file"], s["line"]))

    def flag_guards(self, flag: str) -> list[dict[str, Any]]:
        """Code (not comment) references to an env flag, with the reading wrapper (getenv, gv, env.flag ...)."""
        out, seen = [], set()
        refs = [(f, off, "literal") for f, off in self.lit_sites.get(flag, [])]
        for n in sorted(self.names_for(flag)):
            refs += [(f, off, n) for f, off in self.ident_sites.get(n, [])
                     if (f.rel, f.line(off)) not in self.decl_lines]
        for f, off, via in refs:
            ln = f.line(off)
            if (f.rel, ln) in seen:
                continue
            seen.add((f.rel, ln))
            i = bisect.bisect_left(f.nl, off)
            start = f.nl[i - 1] + 1 if i > 0 else 0
            m = WRAP_RE.search(f.code[start:off]) if via == "literal" else None
            out.append({"file": f.rel, "line": ln, "via": via,
                        "wrapper": m.group(1) if m else (None if via == "literal" else f"alias:{via}"),
                        "code": f.line_text(off).strip()[:200]})
        return sorted(out, key=lambda s: (s["file"], s["line"]))

    def all_env_flags(self) -> set[str]:
        return {lit for lit in self.lit_sites if ENV_RE.match(lit)}

    def token_fields(self) -> dict[str, Any]:
        for f in self.files:
            m = re.search(r"\bbool\s+token_fields\s*\([^)]*\)\s*\{", f.code)
            if not m:
                continue
            a, b = _brace_body(f.code, m.end() - 1)
            body = f.code[a:b]
            tags: dict[str, dict[str, Any]] = {}
            for idm in re.finditer(r"\bkTag\w+", body):
                for val in sorted(self.aliases.get(idm.group(0), ())):
                    tags.setdefault(val, {"const": idm.group(0), "line": f.line(a + idm.start())})
            for lm in re.finditer(r'\bt\s*==\s*"', body):
                off = a + lm.end() - 1
                for loff, lit in f.literals:
                    if loff == off:
                        tags.setdefault(lit, {"const": None, "line": f.line(off)})
            stages = sorted(set(re.findall(r"\bkFitq\w*Stage\b", body)))
            nums = sorted({int(x) for x in re.findall(r"\bstage\s*==\s*(\d+)", body)})
            return {"file": f.rel, "line": f.line(m.start()), "tags": dict(sorted(tags.items())),
                    "fitq_stage_consts": stages, "fitq_stage_numbers": nums}
        return {"file": None, "line": None, "tags": {}, "fitq_stage_consts": [], "fitq_stage_numbers": []}


# =============================================================================================
# .hsaco: ELF64 symbols + AMDGPU msgpack metadata (NT_AMDGPU_METADATA = 32)
# =============================================================================================
class _MsgPack:
    def __init__(self, data: bytes):
        self.d, self.i = data, 0

    def _take(self, n: int) -> bytes:
        b = self.d[self.i:self.i + n]
        if len(b) != n:
            raise ValueError("truncated msgpack")
        self.i += n
        return b

    def _u(self, fmt_: str) -> int:
        size = struct.calcsize(fmt_)
        return struct.unpack(fmt_, self._take(size))[0]

    def read(self) -> Any:
        t = self._take(1)[0]
        if t <= 0x7F:
            return t
        if t >= 0xE0:
            return t - 0x100
        if 0x80 <= t <= 0x8F:
            return self._map(t & 0x0F)
        if 0x90 <= t <= 0x9F:
            return [self.read() for _ in range(t & 0x0F)]
        if 0xA0 <= t <= 0xBF:
            return self._take(t & 0x1F).decode("utf-8", "replace")
        simple = {0xC0: None, 0xC2: False, 0xC3: True}
        if t in simple:
            return simple[t]
        ints = {0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q", 0xD0: ">b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q",
                0xCA: ">f", 0xCB: ">d"}
        if t in ints:
            return self._u(ints[t])
        if t in (0xD9, 0xDA, 0xDB):
            n = self._u({0xD9: ">B", 0xDA: ">H", 0xDB: ">I"}[t])
            return self._take(n).decode("utf-8", "replace")
        if t in (0xC4, 0xC5, 0xC6):
            return self._take(self._u({0xC4: ">B", 0xC5: ">H", 0xC6: ">I"}[t]))
        if t in (0xDC, 0xDD):
            return [self.read() for _ in range(self._u(">H" if t == 0xDC else ">I"))]
        if t in (0xDE, 0xDF):
            return self._map(self._u(">H" if t == 0xDE else ">I"))
        raise ValueError(f"unsupported msgpack type 0x{t:02x}")

    def _map(self, n: int) -> dict:
        out = {}
        for _ in range(n):
            k = self.read()
            out[k if isinstance(k, str) else str(k)] = self.read()
        return out


def parse_hsaco(data: bytes) -> dict[str, Any]:
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not a little-endian ELF64 object")
    e_shoff, = struct.unpack_from("<Q", data, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    secs = []
    for i in range(e_shnum):
        name, stype, _flags, _addr, off, size, link, _info, _align, entsize = struct.unpack_from(
            "<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
        secs.append({"name_off": name, "type": stype, "off": off, "size": size, "link": link, "entsize": entsize})
    shstr = secs[e_shstrndx]

    def cstr(base: int, off: int) -> str:
        end = data.index(b"\0", base + off)
        return data[base + off:end].decode("utf-8", "replace")

    for s in secs:
        s["name"] = cstr(shstr["off"], s["name_off"])
    funcs: dict[str, int] = {}
    kds: set[str] = set()
    for s in secs:
        if s["type"] != 2:  # SHT_SYMTAB
            continue
        strtab = secs[s["link"]]
        for j in range(s["size"] // (s["entsize"] or 24)):
            st_name, st_info, _o, _shndx, _v, st_size = struct.unpack_from("<IBBHQQ", data, s["off"] + j * 24)
            if not st_name:
                continue
            nm = cstr(strtab["off"], st_name)
            if (st_info & 0xF) == 2 and (st_info >> 4) in (1, 2):  # STT_FUNC, GLOBAL|WEAK
                funcs[nm] = st_size
            elif nm.endswith(".kd"):
                kds.add(nm[:-3])
    meta: dict[str, dict[str, Any]] = {}
    for s in secs:
        if s["type"] != 7:  # SHT_NOTE
            continue
        p, end = s["off"], s["off"] + s["size"]
        while p + 12 <= end:
            namesz, descsz, ntype = struct.unpack_from("<III", data, p)
            name = data[p + 12:p + 12 + namesz].rstrip(b"\0")
            dstart = p + 12 + ((namesz + 3) & ~3)
            if name == b"AMDGPU" and ntype == 32:
                doc = _MsgPack(data[dstart:dstart + descsz]).read()
                for k in doc.get("amdhsa.kernels", []) if isinstance(doc, dict) else []:
                    meta[str(k.get(".name"))] = k
            p = dstart + ((descsz + 3) & ~3)
    text = sum(s["size"] for s in secs if s["name"] == ".text")
    kernels = {}
    for name in sorted(set(kds) | set(meta)):
        k = meta.get(name, {})
        kernels[name] = {
            "vgpr_count": k.get(".vgpr_count"), "sgpr_count": k.get(".sgpr_count"),
            "vgpr_spill_count": k.get(".vgpr_spill_count"), "sgpr_spill_count": k.get(".sgpr_spill_count"),
            "group_segment_fixed_size": k.get(".group_segment_fixed_size"),
            "private_segment_fixed_size": k.get(".private_segment_fixed_size"),
            "kernarg_segment_size": k.get(".kernarg_segment_size"),
            "max_flat_workgroup_size": k.get(".max_flat_workgroup_size"),
            "text_bytes": funcs.get(name),
        }
    return {"object_text_bytes": text, "kernels": kernels}


def scan_hsaco(repo: Path) -> dict[str, Any]:
    d = repo / "build-gpu" / "hsaco"
    out: dict[str, Any] = {"dir": str(d), "objects": {}, "manifest": {}, "errors": []}
    sums = d / "SHA256SUMS"
    if sums.is_file():
        for ln, line in enumerate(sums.read_text().splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 3:
                out["errors"].append(f"SHA256SUMS:{ln}: not 3-column")
                continue
            out["manifest"][parts[2]] = {"sha256": parts[0], "bytes": int(parts[1])}
        out["manifest_sha256"] = sha256_file(sums)
    else:
        out["errors"].append("build-gpu/hsaco/SHA256SUMS missing")
    for p in sorted(d.glob("*.hsaco")) if d.is_dir() else []:
        data = p.read_bytes()
        rec: dict[str, Any] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        try:
            rec.update(parse_hsaco(data))
        except (ValueError, struct.error, IndexError) as exc:
            rec["parse_error"] = str(exc)
            rec["kernels"] = {}
        out["objects"][p.name] = rec
    return out


def parse_gates(repo: Path) -> dict[str, dict[str, Any]]:
    p = repo / "ops" / "kernels" / "hsaco_gates.txt"
    gates = {}
    if p.is_file():
        for ln, line in enumerate(p.read_text().splitlines(), 1):
            line = line.split("#", 1)[0].strip()
            if line:
                parts = line.split()
                gates[parts[0]] = {"class": parts[1] if len(parts) > 1 else None,
                                   "waiver_vgpr": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None,
                                   "line": ln}
    return gates


# =============================================================================================
# Bench script: AST evaluation (never imported, never executed)
# =============================================================================================
class _Dyn(str):
    """Marker for values the static evaluator cannot know (still a string so flags stay printable)."""


class BenchEval:
    def __init__(self, path: Path):
        self.path = path
        self.src = path.read_text(encoding="utf-8")
        self.tree = ast.parse(self.src, filename=str(path))
        self.env: dict[str, Any] = {}
        for node in self.tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                self.env[node.targets[0].id] = self.ev(node.value)

    def ev(self, n: ast.AST) -> Any:
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return self.env.get(n.id, _Dyn(f"<{n.id}>"))
        if isinstance(n, ast.Dict):
            return {self.ev(k): self.ev(v) for k, v in zip(n.keys, n.values) if k is not None}
        if isinstance(n, (ast.List, ast.Tuple)):
            vals = [self.ev(e) for e in n.elts]
            return vals if isinstance(n, ast.List) else tuple(vals)
        if isinstance(n, ast.BinOp):
            a, b = self.ev(n.left), self.ev(n.right)
            if isinstance(n.op, ast.Add) and isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
                return list(a) + list(b)
            if isinstance(n.op, ast.Add) and isinstance(a, str) and isinstance(b, str):
                return a + b
            if isinstance(n.op, ast.Div) and isinstance(a, str) and isinstance(b, str):
                return f"{a.rstrip('/')}/{b}"
            if isinstance(n.op, ast.Mult) and isinstance(a, str) and isinstance(b, int):
                return a * b
            return _Dyn("<expr>")
        if isinstance(n, ast.Call):
            fn = n.func.id if isinstance(n.func, ast.Name) else None
            if fn == "dict" and not n.args:
                return {kw.arg: self.ev(kw.value) for kw in n.keywords if kw.arg}
            if fn == "str" and len(n.args) == 1:
                v = self.ev(n.args[0])
                return v if isinstance(v, str) else _Dyn("<str>")
            if fn == "Path" and len(n.args) == 1:
                return self.ev(n.args[0])
            return _Dyn(f"<call {fn}>")
        if isinstance(n, ast.JoinedStr):
            parts = []
            for v in n.values:
                parts.append(v.value if isinstance(v, ast.Constant) else str(self.ev(v.value)))
            return "".join(parts)
        if isinstance(n, ast.Attribute):
            return _Dyn(f"<attr {n.attr}>")
        return _Dyn("<?>")

    def arms(self, raw_env: dict[str, str]) -> dict[str, dict[str, Any]]:
        arms = self.env.get("ARMS")
        if not isinstance(arms, dict):
            raise ValueError(f"{self.path}: no static ARMS dict")
        common = self.env.get("COMMON", {}) if isinstance(self.env.get("COMMON"), dict) else {}
        out = {}
        for name, spec in arms.items():
            if not isinstance(spec, tuple) or len(spec) < 6:
                out[name] = {"error": "unrecognized arm tuple", "flags": {}}
                continue
            layers, tests, ref, lossless, overlay, raw = spec[:6]
            flags: dict[str, Any] = dict(raw_env) if raw is True else {}
            for layer in [common, *(layers if isinstance(layers, list) else [])]:
                if not isinstance(layer, dict):
                    continue
                for k, v in layer.items():
                    if v is None:
                        flags.pop(k, None)
                    else:
                        flags[k] = v
            line = next((k.lineno for k in ast.walk(self.tree) if isinstance(k, ast.Constant) and k.value == name), None)
            out[name] = {"flags": dict(sorted(flags.items())), "reference_arm": ref, "lossless_gate": lossless,
                         "raw": raw is True, "line": line,
                         "tests": sorted({t[0] for t in tests if isinstance(t, tuple)}) if isinstance(tests, list) else [],
                         "speed_arm": True}
        return out


def read_env_file(path: Path) -> dict[str, str]:
    """Static parse of KEY=VALUE / export KEY=VALUE lines (no shell evaluation)."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"\s*(?:export\s+)?([A-Za-z_]\w*)=(.*)$", line)
        if m and m.group(1).startswith(("VJ_", "VEGAJET_")):
            v = m.group(2).split(" #", 1)[0].strip().strip("'\"")
            out[m.group(1)] = v
    return out


# =============================================================================================
# Audit
# =============================================================================================
def protected_pins(lanes_root: Path) -> dict[str, list[dict[str, str]]]:
    pins: dict[str, list[dict[str, str]]] = {}
    for wave in PROTECTED_WAVES:
        for f in sorted(glob.glob(str(lanes_root / f"s3_lanes_{wave}" / "**" / "SHA256SUMS"), recursive=True)):
            for line in Path(f).read_text(errors="replace").splitlines():
                parts = line.split()
                if len(parts) >= 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
                    name = os.path.basename(parts[-1].lstrip("*"))
                    if name.endswith(".hsaco"):
                        pins.setdefault(name, []).append({"sha256": parts[0], "source": os.path.relpath(f, lanes_root)})
    return pins


def audit(repo: Path, bench: Path | None, lanes_root: Path, contract_path: Path | None,
          run_dirs: list[Path] | None = None) -> dict[str, Any]:
    idx = CxxIndex(repo)
    hs = scan_hsaco(repo)
    gates = parse_gates(repo)
    tf = idx.token_fields()
    contract_error: str | None = None
    if contract_path is None or not contract_path.is_file() or contract_path.is_symlink():
        contract = {"flags": {}}
        contract_error = f"required lineage contract missing or invalid: {contract_path}"
    else:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        if not isinstance(contract, dict) or not isinstance(contract.get("flags"), dict):
            raise ValueError(f"lineage contract {contract_path} must be a JSON object with a 'flags' object")
    contract_flags: dict[str, Any] = contract.get("flags", {})

    sym_objects: dict[str, list[str]] = {}
    for obj, rec in hs["objects"].items():
        for k in rec.get("kernels", {}):
            sym_objects.setdefault(k, []).append(obj)

    # ---- bench arms
    arms: dict[str, Any] = {}
    bench_info: dict[str, Any] = {}
    if bench and bench.is_file():
        be = BenchEval(bench)
        raw_path = Path(str(be.env.get("RAW_ENV", "")))
        raw_env = read_env_file(raw_path) if str(raw_path) and not isinstance(be.env.get("RAW_ENV"), _Dyn) else {}
        arms = be.arms(raw_env)
        bench_info = {"path": str(bench), "sha256": sha256_file(bench), "raw_env": str(raw_path),
                      "raw_env_flags": len(raw_env)}

    # ---- flags: everything the bench enables + everything contracted
    flag_names = set(contract_flags)
    for a in arms.values():
        flag_names |= {k for k, v in a["flags"].items() if ENV_RE.match(k)}
    flags: dict[str, Any] = {}
    for fl in sorted(flag_names):
        flags[fl] = {"cpp_guards": idx.flag_guards(fl),
                     "bench_arms": {n: a["flags"][fl] for n, a in sorted(arms.items()) if fl in a["flags"]},
                     "contract": fl in contract_flags}

    # ---- kernels: contracted ones (full lineage) + every symbol in installed .hsaco (presence/metrics)
    kernels: dict[str, Any] = {}

    def kernel_rec(sym: str, token: dict[str, Any] | None) -> dict[str, Any]:
        metrics = None
        for obj in sorted(sym_objects.get(sym, [])):
            metrics = hs["objects"][obj]["kernels"].get(sym)
            break
        rec = {"hsaco": sorted(sym_objects.get(sym, [])), "dispatch_sites": idx.sites(sym),
               "gate": gates.get(sym), "metrics": metrics}
        if token is None:
            rec["token_fields"] = {"status": "UNCONTRACTED"}
        elif token.get("exempt"):
            rec["token_fields"] = {"status": "EXEMPT", "reason": token["exempt"]}
        else:
            tag = token.get("tag")
            hit = tf["tags"].get(tag)
            stage = token.get("stage_const")
            ok = hit is not None and (stage is None or stage in tf["fitq_stage_consts"])
            rec["token_fields"] = {"status": "ALLOWLISTED" if ok else "MISSING", "tag": tag, "stage_const": stage,
                                   "allowlist_line": hit["line"] if hit else None}
        return rec

    for fl, spec in sorted(contract_flags.items()):
        for sym in spec.get("kernels", []):
            kernels[sym] = kernel_rec(sym, spec.get("token_fields", {}))
    contracted = set(kernels)

    # ---- chains: ENV_FLAG -> C++ guard -> token_fields -> dispatch site -> .hsaco -> bench arm
    chains, violations = [], []
    if contract_error:
        violations.append({"rule": "b", "kind": "MISSING_CONTRACT", "contract": str(contract_path),
                           "detail": contract_error})
    for fl, spec in sorted(contract_flags.items()):
        g = flags[fl]["cpp_guards"]
        if not g:
            violations.append({"rule": "b", "kind": "UNGUARDED_FLAG", "flag": fl,
                               "detail": f"{fl} has no C++ guard site"})
        for sym in spec.get("kernels", []):
            k = kernels[sym]
            status = []
            if not k["dispatch_sites"]:
                status.append("UNWIRED_DISPATCH")
            if not k["hsaco"]:
                status.append("MISSING_HSACO")
            if k["token_fields"]["status"] == "MISSING":
                status.append("MISSING_TOKEN_FIELDS")
            for st in status:
                violations.append({"rule": "b", "kind": st, "flag": fl, "kernel": sym,
                                   "detail": f"{fl} -> {sym}: {st}"})
            chains.append({
                "env_flag": fl, "cpp_guard": [f"{s['file']}:{s['line']}" for s in g][:8],
                "cpp_guard_count": len(g), "token_fields": k["token_fields"],
                "dispatch_site": [f"{s['file']}:{s['line']}" for s in k["dispatch_sites"]][:8],
                "dispatch_site_count": len(k["dispatch_sites"]), "hsaco": k["hsaco"],
                "bench_arm": sorted(n for n, v in flags[fl]["bench_arms"].items() if not _off(v)),
                "kernel": sym, "status": "OK" if not status and g else "BROKEN",
            })

    # (b) every flag a bench arm enables must be guarded somewhere in C++
    for fl, rec in flags.items():
        enabled_in = sorted(n for n, v in rec["bench_arms"].items() if not _off(v))
        if enabled_in and not rec["cpp_guards"] and fl not in contract_flags:
            violations.append({"rule": "b", "kind": "UNGUARDED_FLAG", "flag": fl, "arms": enabled_in,
                               "detail": f"{fl} enabled in {enabled_in} but read nowhere in C++"})

    # (a) instrumentation in speed arms
    for name, a in sorted(arms.items()):
        leaks = sorted(k for k, v in a["flags"].items() if INSTRUMENTATION_FLAG.search(k) and not _off(v))
        if a.get("speed_arm") and leaks:
            violations.append({"rule": "a", "kind": "INSTRUMENTED_SPEED_ARM", "arm": name, "flags": leaks,
                               "detail": f"speed arm {name} (line {a.get('line')}) enables {leaks}"})

    # historical run snapshots (live_*/env.json next to the bench): contaminated tok/s
    history = []
    for d in run_dirs or []:
        envp = d / "env.json"
        if not envp.is_file():
            continue
        try:
            meta = json.loads(envp.read_text())
        except json.JSONDecodeError:
            continue
        fl = meta.get("flags", {})
        leaks = sorted(k for k, v in fl.items() if INSTRUMENTATION_FLAG.search(k) and not _off(v))
        if leaks:
            verdict = None
            sp = d / "summary.json"
            if sp.is_file():
                try:
                    verdict = json.loads(sp.read_text()).get("verdict")
                except json.JSONDecodeError:
                    pass
            history.append({"run": d.name, "mode": meta.get("mode"), "flags": leaks, "verdict": verdict,
                            "detail": f"{d.name}: tok/s measured with {leaks} enabled (not a speed number)"})

    # (c) protected W28-W33 hsaco drift
    pins = protected_pins(lanes_root)
    drift, pinned_missing, stale = [], [], []
    for name, plist in sorted(pins.items()):
        cur = hs["manifest"].get(name)
        if cur is None:
            pinned_missing.append({"name": name, "pins": plist})
            continue
        if cur["sha256"] not in {x["sha256"] for x in plist}:
            drift.append({"name": name, "manifest_sha256": cur["sha256"], "pins": plist})
            violations.append({"rule": "c", "kind": "PROTECTED_HSACO_DRIFT", "hsaco": name,
                               "detail": f"{name}: manifest {cur['sha256'][:16]} matches no W28-W33 pin "
                                         f"({sorted({x['source'] for x in plist})})"})
    for name, rec in sorted(hs["manifest"].items()):
        obj = hs["objects"].get(name)
        if obj is None or obj["sha256"] != rec["sha256"] or obj["bytes"] != rec["bytes"]:
            stale.append(name)
            violations.append({"rule": "c", "kind": "STALE_MANIFEST", "hsaco": name,
                               "detail": f"{name}: installed file does not match SHA256SUMS"})
    unlisted = sorted(set(hs["objects"]) - set(hs["manifest"]))
    for name in unlisted:
        violations.append({"rule": "c", "kind": "UNLISTED_HSACO", "hsaco": name,
                           "detail": f"{name}: installed but not listed in SHA256SUMS"})
    for e in hs["errors"]:
        violations.append({"rule": "c", "kind": "MANIFEST_ERROR", "detail": e})

    # informational: kernels in installed objects that nothing on the host references
    host_unref = sorted(s for s in sym_objects if s not in contracted and not idx.sites(s))
    for sym in sorted(sym_objects):
        if sym not in kernels:
            kernels[sym] = {"hsaco": sorted(sym_objects[sym]), "gate": gates.get(sym),
                            "metrics": hs["objects"][sorted(sym_objects[sym])[0]]["kernels"].get(sym),
                            "token_fields": {"status": "UNCONTRACTED"}, "dispatch_sites": None}

    violations.sort(key=lambda v: (v["rule"], v["kind"], json.dumps(v, sort_keys=True)))
    return {
        "schema": SCHEMA,
        "inputs": {"repo": str(repo), "bench": bench_info, "lanes_root": str(lanes_root),
                   "contract": str(contract_path) if contract_path else None,
                   "contract_sha256": sha256_file(contract_path) if contract_path and contract_path.is_file() else None,
                   "hsaco_manifest_sha256": hs.get("manifest_sha256"),
                   "cxx_files_scanned": len(idx.files)},
        "chains": chains,
        "flags": flags,
        "kernels": dict(sorted(kernels.items())),
        "token_fields_allowlist": tf,
        "bench_arms": arms,
        "hsaco": {"installed": len(hs["objects"]), "manifest_entries": len(hs["manifest"]),
                  "parse_errors": sorted(n for n, o in hs["objects"].items() if "parse_error" in o)},
        "protected": {"pinned_names": len(pins), "drift": drift, "pinned_not_installed": pinned_missing,
                      "stale_manifest": stale, "unlisted": unlisted},
        "lint": {"violations": violations, "counts": {r: sum(1 for v in violations if v["rule"] == r) for r in "abc"},
                 "historical_runs": history,
                 "info": {"cpp_env_flags_total": len(idx.all_env_flags()),
                          "hsaco_kernels_without_host_reference": host_unref}},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="static_lineage_auditor.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    ap.add_argument("--lanes-root", type=Path, default=SWARM)
    ap.add_argument("--contract", type=Path, default=None,
                    help=f"lineage contract JSON (default: find {DEFAULT_CONTRACT.name} next to this script or in cwd)")
    ap.add_argument("--run-dir", type=Path, action="append",
                    help="run snapshot dirs (env.json) to audit; default: live_* next to the bench")
    ap.add_argument("--out", type=Path, default=Path("code_map.json"))
    ap.add_argument("--lint-bench", action="store_true")
    ap.add_argument("--strict-history", action="store_true",
                    help="also fail on instrumented historical run snapshots")
    ap.add_argument("--pretty", action="store_true")
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return 1 if exc.code else 0
    if not args.repo.is_dir():
        print(json.dumps({"status": "INPUT_ERROR", "error": f"repo not found: {args.repo}"}))
        return 1
    contract_path = args.contract
    if contract_path is None:
        contract_path = DEFAULT_CONTRACT
        for cand in (DEFAULT_CONTRACT, Path.cwd() / "lineage_contract.json"):
            if cand.is_file() and not cand.is_symlink():
                contract_path = cand
                break
    run_dirs = args.run_dir
    if run_dirs is None and args.bench and args.bench.is_file():
        run_dirs = sorted(p for p in args.bench.parent.glob("live_*") if p.is_dir())
    try:
        cmap = audit(args.repo.resolve(), args.bench, args.lanes_root, contract_path, run_dirs)
    except (OSError, ValueError, SyntaxError) as exc:
        print(json.dumps({"status": "INPUT_ERROR", "error": str(exc)}))
        return 1
    repo = str(args.repo.resolve())
    out = args.out.resolve()
    if out == Path(repo) or Path(repo) in out.parents:
        print(json.dumps({"status": "INPUT_ERROR", "error": "refusing to write inside the read-only repo"}))
        return 1
    out.write_text(json.dumps(cmap, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    lint = cmap["lint"]
    summary = {"status": "LINT_FAIL" if lint["violations"] else "LINT_OK", "code_map": str(out),
               "counts": lint["counts"], "chains": [{k: c[k] for k in ("env_flag", "kernel", "status")}
                                                    for c in cmap["chains"]],
               "violations": [v["detail"] for v in lint["violations"]],
               "historical_instrumented_runs": [h["detail"] for h in lint["historical_runs"]],
               "protected": {k: (len(v) if isinstance(v, list) else v) for k, v in cmap["protected"].items()}}
    print(json.dumps(summary, indent=2 if args.pretty else None, sort_keys=True))
    missing_contract = any(v.get("kind") == "MISSING_CONTRACT" for v in lint["violations"])
    if missing_contract:
        return 2  # fail closed even without --lint-bench
    if not args.lint_bench:
        return 0
    bad = bool(lint["violations"]) or (args.strict_history and bool(lint["historical_runs"]))
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
