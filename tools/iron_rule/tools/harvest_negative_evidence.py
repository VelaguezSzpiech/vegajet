#!/usr/bin/env python3
"""Harvest machine-readable negative evidence (dead ends) for VegaJet DS4.1.

Offline, CPU-only, read-only over the swarm lane documents.  The output
NEGATIVE_EVIDENCE_DB.json is a deduplicated list of rules, each with:

    id, category, pattern, root_cause, source_file, rule_check

plus optional structured metadata (``check``, ``occurrences``,
``also_seen_in``) used by ``--check-proposal``.

Usage:
    python3 harvest_negative_evidence.py
    python3 harvest_negative_evidence.py --out NEGATIVE_EVIDENCE_DB.json
    python3 harvest_negative_evidence.py --check-proposal proposal.json
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = __import__("os").environ.get("VJ_SWARM_ROOT", __import__("os").path.expanduser("~/.local/state/vegajet-ds41"))
LEDGER_PATH = (
    "$VJ_SWARM_ROOT/history/"
    "genesis-exp/OPTIMIZATION-LEDGER-2026-12-14.md"
)
WORKER_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = str(
    Path(__file__).resolve().parent.parent / "catalogs" / "NEGATIVE_EVIDENCE_DB.json"
)

TARGET_BASENAMES = ("DIAGNOSIS.md", "AUDIT.md", "REPORT.md", "summary.json")
CATEGORIES = ("HANG", "ISA_HAZARD", "REGRESSION", "PARITY", "WIRING")
CATEGORY_ORDER = {c: i for i, c in enumerate(CATEGORIES)}


# ---------------------------------------------------------------------------
# Rule catalog: domain rules distilled from the lane documents.
#
# ``triggers`` are case-insensitive regexes applied to normalized text.
# ``check`` is the machine-checkable predicate used by --check-proposal.
# ---------------------------------------------------------------------------

def _kw(*patterns: str) -> Dict[str, Any]:
    return {"kind": "keywords", "patterns": list(patterns)}


def _thr(field: str, op: str, value: float, patterns: Sequence[str]) -> Dict[str, Any]:
    return {
        "kind": "threshold",
        "field": field,
        "op": op,
        "value": value,
        "keywords": list(patterns),
    }


def _all(*clauses: Dict[str, Any]) -> Dict[str, Any]:
    return {"kind": "all", "clauses": list(clauses)}


def _any(*clauses: Dict[str, Any]) -> Dict[str, Any]:
    return {"kind": "any", "clauses": list(clauses)}


def _flag_conflict(*flags: str) -> Dict[str, Any]:
    return {"kind": "flag_conflict", "flags": list(flags)}


CATALOG: List[Dict[str, Any]] = [
    # ------------------------------------------------------------------ HANG
    {
        "slug": "cross_wg_spin_barrier",
        "category": "HANG",
        "pattern": "cross-WG spin barrier",
        "triggers": [r"no cross[- ]WG spin barrier", r"cross[- ]WG spin (?:barrier|wait)"],
        "root_cause": (
            "A cross-workgroup spin barrier can deadlock on gfx906 when waves are "
            "not guaranteed co-resident; synchronization must stay within a WG."
        ),
        "rule_check": "REJECT proposal that adds a cross-WG spin barrier or spin-wait.",
        "check": _kw(r"cross[- ]wg\s+spin", r"cross[- ]workgroup\s+(?:spin|barrier)\s+(?:wait|loop)"),
    },
    {
        "slug": "ring_drain_timeout_skips_quarantine",
        "category": "HANG",
        "pattern": "published ring-drain timeout bypasses quarantine",
        "triggers": [
            r"ring.drain timeout.*(?:bypass|no callback|empty callback|quarantine)",
            r"published ring drain timeout.*quarantine",
            r"forced.flush.*(?:quarantine|poison clear|fail to prove)",
        ],
        "root_cause": (
            "A published ring-drain timeout returns failure with an empty callback "
            "and leaves process poison clear; further submissions remain admissible "
            "while CP consumption is unproven."
        ),
        "rule_check": (
            "REJECT any ring-drain/forced-flush timeout path that does not capture "
            "all ranks and quarantine before returning or logging."
        ),
        "check": _kw(
            r"ring[- ]drain timeout.*(?:bypass|no quarantine|empty callback)",
            r"forced[- ]flush.*(?:no quarantine|poison clear)",
        ),
    },
    {
        "slug": "print_before_all_rank_capture",
        "category": "HANG",
        "pattern": "error print placed before all-rank timeout capture",
        "triggers": [
            r"calls? `?fprintf\(stderr.*before `?wait_idle",
            r"production prints before all[- ]rank capture",
            r"blocked stderr can delay capture indefinitely",
        ],
        "root_cause": (
            "Printing the failed GPU before sampling all peers lets a blocked stderr "
            "delay the snapshot indefinitely while other ranks advance."
        ),
        "rule_check": (
            "REJECT a timeout/error path that prints or quarantines before sampling "
            "every active rank."
        ),
        "check": _kw(
            r"fprintf\(stderr.*before.*wait_idle",
            r"prints? before all[- ]rank capture",
        ),
    },
    {
        "slug": "missing_mapping_deref_before_na",
        "category": "HANG",
        "pattern": "unconditional dereference of missing AQL mapping on timeout",
        "triggers": [
            r"missing mappings? can fault before `?NA",
            r"unconditionally loads through the signal and both counter pointers",
            r"fail closed without dereferencing absent fields",
        ],
        "root_cause": (
            "On a completion failure the diagnostic path dereferences null signal "
            "and counter pointers instead of printing NA, crashing the reporter."
        ),
        "rule_check": (
            "REJECT any forensic timeout path that dereferences an unvalidated AQL "
            "completion signal or counter pointer."
        ),
        "check": _kw(
            r"dereferenc\w*.*(?:null|missing|absent).*(?:signal|counter|mapping)",
            r"missing mapping.*(?:fault|crash|deref)",
        ),
    },
    {
        "slug": "sticky_abort_not_observed_by_wg",
        "category": "HANG",
        "pattern": "sticky abort flag not observed across the workgroup",
        "triggers": [
            r"sticky (?:failure|abort)",
            r"atomicOr\(\.\.\., 2u\).*ar_fence_system",
            r"whole workgroup observes its sticky",
        ],
        "root_cause": (
            "The producer signals rejection with a global atomicOr plus system "
            "fence; consumers that skip observing the sticky flag can hang or "
            "continue on poisoned output."
        ),
        "rule_check": (
            "REJECT a kernel change that emits a sticky abort flag without every "
            "consumer observing it before use."
        ),
        "check": _kw(r"sticky (?:abort|failure).*not observ", r"skip\w* sticky (?:flag|abort)"),
    },
    {
        "slug": "kernarg_slot_exhaustion",
        "category": "HANG",
        "pattern": "KFD upload slot exhaustion on wide row deltas",
        "triggers": [
            r"KFD upload slot exhaustion",
            r"513-row.*2,?052 copies.*2,?048",
            r"ring flush does not retire kernargs",
        ],
        "root_cause": (
            "A 513-row dynamic-shortlist delta needs ~2,052 copy packets but the "
            "legacy kernarg ring has 2,048 slots; a ring flush does not retire them."
        ),
        "rule_check": (
            "REJECT upload batching that can exceed the 2,048 legacy kernarg slots "
            "or that assumes a ring flush retires kernargs."
        ),
        "check": _kw(
            r"\b(?:2,?052|513[- ]row)\b.*(?:slot|kernarg|copy)",
            r"exceed\w*.*2,?048.*(?:slot|kernarg)",
        ),
    },
    {
        "slug": "server_startup_exit_hang",
        "category": "HANG",
        "pattern": "multi-slot server exits during startup",
        "triggers": [r"server exited during startup"],
        "root_cause": (
            "The 4-slot live arm did not reach serving; startup aborted before any "
            "parity or throughput measurement."
        ),
        "rule_check": (
            "REJECT promoting multi-slot config unless the live server completes "
            "startup and serving on all three ranks."
        ),
        "check": _kw(r"server exited (?:during|early during) startup"),
    },
    # ------------------------------------------------------------ ISA_HAZARD
    {
        "slug": "vgpr_over_40_cap",
        "category": "ISA_HAZARD",
        "pattern": "VGPR count above the 40-VGPR cap",
        "triggers": [
            r"42 VGPR.*above the 40[- ]VGPR cap",
            r"both used 42 VGPR",
            r"exceeded.*40[- ]VGPR",
        ],
        "root_cause": (
            "Full-row LDS router variants compiled to 42 VGPR, above the 40-VGPR "
            "cap even with a shorter load cluster; narrower strips were required."
        ),
        "rule_check": (
            "REJECT kernel candidate with vgpr_max > 40 on gfx906."
        ),
        "check": _thr(
            "vgpr",
            ">",
            40,
            [r"\b(?:4[1-9]|[5-9]\d|\d{3,})\s*VGPR\b", r"vgpr(?:_max|_count)?\s*[:=]\s*(?:4[1-9]|[5-9]\d|\d{3,})\b"],
        ),
    },
    {
        "slug": "forced_vgpr_cap_creates_scratch",
        "category": "ISA_HAZARD",
        "pattern": "forcing tighter VGPR cap introduces spill/scratch",
        "triggers": [
            r"forcing 40 introduced scratch",
            r"48-register hint spilled",
            r"48[- ]register hint.*spill",
        ],
        "root_cause": (
            "Forcing a lower VGPR target (40) or a 48-register hint caused spills; "
            "the 45/48-VGPR natural allocation was kept instead."
        ),
        "rule_check": (
            "REJECT any proposal that lowers the VGPR cap or adds a register hint "
            "when it introduces spills or private scratch."
        ),
        "check": _all(
            _thr("spills", ">", 0, [r"\bspilled\b", r"\bspills?\s*(?:=|:)\s*[1-9]\d*"]),
            _kw(r"forc\w* (?:40|32|tighter).*vgpr", r"(?:40|48)[- ]register hint", r"lower\w* vgpr cap"),
        ),
    },
    {
        "slug": "spill_scratch_any",
        "category": "ISA_HAZARD",
        "pattern": "any VGPR spill or private scratch",
        "triggers": [
            r"spilled \d+(?:/\d+)?\s*B",
            r"spilled \d+\s*V?GPR",
            r"spill[- ]producing",
            r"private (?:scratch|storage)",
            r"scratch each",
            r"zero scratch",
        ],
        "root_cause": (
            "gfx906 kernel variants that spill VGPRs or allocate private scratch "
            "were repeatedly rejected; the accepted objects hold zero spills and "
            "zero scratch."
        ),
        "rule_check": (
            "REJECT kernel candidate with spills > 0 or scratch_bytes > 0."
        ),
        "check": _any(
            _thr("spills", ">", 0, [r"\bspilled\b", r"\bspills?\s*(?:=|:)\s*[1-9]\d*", r"\b[1-9]\d*\s*V?GPR spills?\b"]),
            _thr("scratch_bytes", ">", 0, [r"\b[1-9]\d*\s*B(?:ytes)?\s*(?:private\s*)?(?:scratch|spill)", r"scratch_bytes\s*[:=]\s*[1-9]"]),
        ),
    },
    {
        "slug": "lds_cap_exceeded_full_row",
        "category": "ISA_HAZARD",
        "pattern": "full-row LDS router exceeds LDS budget",
        "triggers": [
            r"20,?848 B LDS",
            r"full[- ]row LDS router",
            r"10 KiB strips instead give 35 VGPR",
        ],
        "root_cause": (
            "Full-row LDS router variants used 20,848 B LDS and 42 VGPR; two 10 KiB "
            "strips fit the budget at 35 VGPR."
        ),
        "rule_check": (
            "REJECT router/kernel candidate exceeding the 10,922 B LDS gate cap "
            "(or the tighter per-object LDS budget)."
        ),
        "check": _thr(
            "lds_bytes",
            ">",
            10922,
            [r"\b(?:1[1-9]\d{3}|[2-9]\d{4})\s*B?\s*LDS\b", r"lds_bytes\s*[:=]\s*(?:1[1-9]\d{3}|[2-9]\d{4})"],
        ),
    },
    {
        "slug": "unbounded_unroll_private_storage",
        "category": "ISA_HAZARD",
        "pattern": "unbounded stripe unrolling overflows private storage",
        "triggers": [
            r"unbounded 20[- ]stripe.*584 B private storage",
            r"limiting each cluster to two stripes removed it",
        ],
        "root_cause": (
            "Unbounded 20-stripe dual-HC unrolling needed 584 B private storage; "
            "capping each cluster at two stripes removed it."
        ),
        "rule_check": (
            "REJECT unbounded multi-stripe unrolling that enlarges live ranges or "
            "private storage; bound each cluster's stripe count."
        ),
        "check": _kw(r"unbounded.*(?:stripe|unroll)", r"20[- ]stripe.*unroll"),
    },
    {
        "slug": "text_size_16k_gate",
        "category": "ISA_HAZARD",
        "pattern": "kernel text exceeds the 16 KiB entry check",
        "triggers": [
            r"exceeded the repository's tighter 16 KiB entry check",
            r"16,?732 B, still 349 B over",
            r"tighter 16 KiB text",
            r"16 KiB entry check",
        ],
        "root_cause": (
            "Trunk-MEGA pre two-width build passed strict/audit but exceeded the "
            "16,384 B text entry check (16,732 B); single-width compaction was needed."
        ),
        "rule_check": (
            "REJECT kernel object with text_bytes > 16384."
        ),
        "check": _thr(
            "text_bytes",
            ">",
            16384,
            [r"\b(?:16,?7\d{2}|1[7-9],?\d{3}|[2-9]\d,?\d{3})\s*B\b", r"text_bytes\s*[:=]\s*(?:1[7-9]\d{3}|[2-9]\d{4})"],
        ),
    },
    {
        "slug": "static_audit_floor_x4_wait",
        "category": "ISA_HAZARD",
        "pattern": "static audit x4/wait floor not met",
        "triggers": [
            r"not the repository's 2\.5 audit floor",
            r"2\.5 static audit floors?",
            r"low x4/wait",
            r"x4/wait ratio falls from 0\.37",
        ],
        "root_cause": (
            "Kernel objects below the 2.5 x4/wait static audit floor (e.g. 1.87 or "
            "0.29) were rejected despite passing resource gates; static wave counts "
            "do not justify promotion."
        ),
        "rule_check": (
            "REJECT candidate with x4_per_wait < 2.5 unless an explicit audit waiver "
            "is recorded."
        ),
        "check": _thr(
            "x4_per_wait",
            "<",
            2.5,
            [r"x4\s*/\s*wait\s*(?:=|:)?\s*0\.\d+", r"x4/wait ratio falls to 0\.\d+"],
        ),
    },
    {
        "slug": "lds_direct_dword_loads",
        "category": "ISA_HAZARD",
        "pattern": "forbidden LDS-direct dword loads or s_bfe_i64",
        "triggers": [
            r"LDS-direct dword loads",
            r"s_bfe_i64",
            r"zero SGPR/VGPR spills, private scratch, FLAT",
        ],
        "root_cause": (
            "The gfx906 strict gate forbids LDS-direct dword loads, s_bfe_i64, FLAT "
            "ops and spills; accepted screen objects report all as zero."
        ),
        "rule_check": (
            "REJECT kernel candidate using s_bfe_i64, FLAT ops, LDS-direct dword "
            "loads, or showing any spill/scratch."
        ),
        "check": _kw(
            r"s_bfe_i64", r"lds[- ]direct dword", r"\bflat\s+(?:ops?|instructions?)\b",
        ),
    },
    {
        "slug": "shared_w4_workspace_ceiling",
        "category": "ISA_HAZARD",
        "pattern": "12-row W4 workspace exceeds the 163,840 B gate floor",
        "triggers": [
            r"157,?440 B, below the 163,?840 B gate floor",
            r"12-row W4 maximum",
        ],
        "root_cause": (
            "The 12-row W4 maximum is 157,440 B, just below the 163,840 B gate "
            "floor; exceeding that row limit would breach the LDS budget."
        ),
        "rule_check": (
            "REJECT shared-W4 candidate with lds_bytes > 163840 or more than 12 rows "
            "per W4 slice."
        ),
        "check": _thr(
            "lds_bytes",
            ">",
            163840,
            [r"\b(?:1[7-9]\d,\d{3}|[2-9]\d{2},\d{3})\s*B\b.*(?:lds|w4|workspace)"],
        ),
    },
    {
        "slug": "int8_checked_publish_scratch",
        "category": "ISA_HAZARD",
        "pattern": "INT8 checked-publish introduced scratch/spills",
        "triggers": [
            r"INT8 16 B.*V6 M6 20 B",
            r"initial checked publish introduced scratch",
            r"left M12 v2 spilled across the entire dense projection",
        ],
        "root_cause": (
            "Merging abort paths in the INT8 checked publish introduced 8-20 B "
            "scratch and M12 spills across the dense projection."
        ),
        "rule_check": (
            "REJECT INT8 publish/abort-path change that reports any scratch or "
            "spill in V5 INT8, V6 M6 or M12 objects."
        ),
        "check": _all(
            _thr("spills", ">", 0, [r"\bspilled\b", r"\bspills?\s*(?:=|:)\s*[1-9]\d*"]),
            _kw(r"int8.*(?:publish|abort)", r"checked publish"),
        ),
    },
    {
        "slug": "full_speculation_draft_scratch",
        "category": "ISA_HAZARD",
        "pattern": "wide by-value boundary record blows VGPR/scratch budget",
        "triggers": [
            r"first by-value Mega had 85 VGPR and 272 B scratch",
            r"Passing the boundary by reference",
            r"nested `?NormArgs`?.{0,40}264 bytes",
            r"spilled 264 bytes for the dual norm kernel",
        ],
        "root_cause": (
            "Passing large boundary records by value (e.g. 85 VGPR/272 B scratch "
            "Mega, 264 B dual-norm spill) blows the register/scratch budget; pass "
            "by reference or use flat self-contained workgroup records."
        ),
        "rule_check": (
            "REJECT kernel/fusion candidate that passes large structs by value and "
            "reports >40 VGPR or >0 scratch/spills."
        ),
        "check": _any(
            _kw(r"by[- ]value.*(?:args|record|struct|mega).*(?:85\s*vgpr|272\s*b)", r"nested normargs.*spill", r"264\s*bytes.*norm"),
            _thr("vgpr", ">", 48, [r"\b(?:4[9]|[5-9]\d|\d{3,})\s*VGPR\b"]),
        ),
    },
    # ------------------------------------------------------------- REGRESSION
    {
        "slug": "reverted_spill_experiments",
        "category": "REGRESSION",
        "pattern": "reverted spill-producing kernel experiment",
        "triggers": [
            r"Reverted? (?:both|the|two|that|this)?[^.]*\b(?:spill|scratch|object|variant)",
            r"Reverted two spill-producing",
            r"Reverted that experiment",
            r"was discarded",
        ],
        "root_cause": (
            "Kernel/schedule experiments that failed the spill, scratch or static "
            "gate were reverted or discarded rather than promoted."
        ),
        "rule_check": (
            "REJECT any candidate marked reverted, discarded or experiment-only "
            "unless the failing gate is re-run clean."
        ),
        "check": _kw(
            r"\breverted\b", r"\bdiscarded\b", r"dead[- ]end",
            r"micro[_-]?bench(?:mark)?\s+only",
        ),
    },
    {
        "slug": "do_not_promote_explicit",
        "category": "REGRESSION",
        "pattern": "explicit do-not-promote verdict",
        "triggers": [
            r"Do not promote this bundle",
            r"Do not promote INT8 as a lossless speedup",
            r"do not promote on static wave counts",
            r"Do not promote[^.]{0,80}",
        ],
        "root_cause": (
            "Documents explicitly mark bundles/arms as do-not-promote because "
            "static gates, dispatch or parity evidence is missing."
        ),
        "rule_check": (
            "REJECT promotion of a bundle/arm whose review verdict is do-not-promote."
        ),
        "check": _kw(r"do[- ]not[- ]promote", r"not promotable", r"verdict\s*[:=]\s*fail"),
    },
    {
        "slug": "barrier_removal_no_gain",
        "category": "REGRESSION",
        "pattern": "barrier removal without deleting launches buys nothing",
        "triggers": [
            r"barrier removal, 0 launches deleted",
            r"clearing barriers without deleting packets buys nothing",
            r"moved Repeat 289\.8",
        ],
        "root_cause": (
            "W31-01 removed barriers without deleting launch packets and moved "
            "Repeat 289.8 -> 291.1 tok/s, confirming no gain."
        ),
        "rule_check": (
            "REJECT barrier-only optimization that does not delete launches or "
            "packets and lacks measured throughput gain."
        ),
        "check": _kw(
            r"barrier removal.*0 launches", r"clear\w* barriers without deleting",
        ),
    },
    {
        "slug": "ep3_toks_regression",
        "category": "REGRESSION",
        "pattern": "EP3 live arm regressed throughput and decode latency",
        "triggers": [
            r"−35\.11%\s*tok/s",
            r"EP3 vs W33 warm.*35\.11",
            r"\+237\.331 ms",
        ],
        "root_cause": (
            "EP3 vs W33 warm lost 35.11% tok/s and added 237.3 ms decode time with "
            "no acceptance change."
        ),
        "rule_check": (
            "REJECT EP3 promotion when warm tok/s delta is negative or decode "
            "latency regresses."
        ),
        "check": _any(
            _kw(r"ep3.*(?:regress|−35\.11|-35\.11|237\.331)", r"-35\.11%\s*tok/s"),
            {"kind": "threshold", "field": "tok_s_delta_pct", "op": "<", "value": 0.0, "keywords": []},
        ),
    },
    {
        "slug": "raw_m1_stamp_regression_attribution",
        "category": "REGRESSION",
        "pattern": "attributing stamp-path regression to H128 or stamps alone",
        "triggers": [
            r"Do not charge the 2\.285 ms/token regression to H128 or to stamp packets alone",
            r"diagnostic switch changes the execution path",
        ],
        "root_cause": (
            "The 2.285 ms/token raw-M1 regression came with a diagnostic switch "
            "that changes the execution path even outside sampled steps; it cannot "
            "be charged to H128 or stamp packets alone."
        ),
        "rule_check": (
            "REJECT attribution of a measured regression to one kernel when a "
            "diagnostic switch changed the execution path outside the sampled steps."
        ),
        "check": _kw(r"charge.*2\.285.*regression", r"stamp packets alone"),
    },
    {
        "slug": "prefix_cache_explicit_zero_disables",
        "category": "REGRESSION",
        "pattern": "explicit VEGAJET_PREFIX_CACHE_DECODE=0 disables EOS capture",
        "triggers": [
            r"VEGAJET_PREFIX_CACHE_DECODE=0`? explicitly",
            r"explicit `?0`? disables it too",
            r"Chat-EOS capture requires the variable to be \*unset\*",
        ],
        "root_cause": (
            "Chat-EOS capture checks that VEGAJET_PREFIX_CACHE_DECODE is unset; an "
            "explicit 0 disables it and re-prefills every assistant turn."
        ),
        "rule_check": (
            "REJECT launcher config that sets VEGAJET_PREFIX_CACHE_DECODE=0 when "
            "multi-turn prefix reuse is expected."
        ),
        "check": _kw(r"VEGAJET_PREFIX_CACHE_DECODE\s*=\s*0", r"prefix.cache.*explicit(?:ly)?\s+0"),
    },
    {
        "slug": "cpu_regression_test_failure",
        "category": "REGRESSION",
        "pattern": "existing CPU regression test fails under candidate",
        "triggers": [
            r"Existing CPU regression test fails",
            r"candidate exited 1 at line 420",
            r"assertion still requires scalar fallback",
            r"test-side ABI reader still treats the packed field as plain E",
        ],
        "root_cause": (
            "The packed prefill router candidate changed mode-3 dispatch from "
            "11,240 to 1,040 but left an existing test asserting scalar fallback; "
            "the test must be updated rather than waived."
        ),
        "rule_check": (
            "REJECT candidate that leaves an existing registered CPU regression "
            "test failing."
        ),
        "check": _kw(
            r"existing cpu regression test fails", r"candidate exited 1 at line",
            r"unmodified tests/.*exited 1",
        ),
    },
    {
        "slug": "wide_linear_not_tree",
        "category": "REGRESSION",
        "pattern": "counting a wide linear suffix as M=12 tree coverage",
        "triggers": [
            r"A wide linear suffix or splice is not a tree",
            r"wide linear verification as tree coverage",
            r"integrated M=12 dynamic tree not established",
        ],
        "root_cause": (
            "A wide linear suffix or splice is not an adaptive tree; 12-row tree "
            "coverage requires branched parent masks, winner commit/rollback and "
            "scalar parity."
        ),
        "rule_check": (
            "REJECT any claim of M=12 dynamic tree coverage based on wide linear "
            "verification or a suffix splice."
        ),
        "check": _kw(
            r"wide linear.*(?:suffix|splice|verification)", r"linear suffix.*tree coverage",
        ),
    },
    {
        "slug": "w44a_full_row_lds_reverted",
        "category": "REGRESSION",
        "pattern": "full-row LDS router variants reverted",
        "triggers": [
            r"Reverted two full[- ]row LDS router variants",
            r"Both used 42 VGPR",
        ],
        "root_cause": (
            "Two full-row LDS router variants were reverted at 42 VGPR/20,848 B LDS; "
            "two 10 KiB strips fit at 35 VGPR."
        ),
        "rule_check": (
            "REJECT full-row LDS router variant that exceeds 40 VGPR or the LDS cap."
        ),
        "check": _all(
            _kw(r"full[- ]row lds router", r"20,?848\s*B\s*lds"),
            _thr("vgpr", ">", 40, [r"\b4[1-9]\s*VGPR\b"]),
        ),
    },
    {
        "slug": "config_drift_bench_driver",
        "category": "REGRESSION",
        "pattern": "bench/daily-driver config drift invalidates scoreboard",
        "triggers": [
            r"Config drift between bench and daily driver",
            r"daily driver reads Engram from SATA",
            r"The scoreboard is not the product",
            r"merged\"* build is uncommitted",
        ],
        "root_cause": (
            "The bench sets flags/assets the daily driver lacks (Engram NVMe, "
            "FITQ_FUSE_W4_ACT, hot swap); the scoreboard therefore does not "
            "describe the shipped product."
        ),
        "rule_check": (
            "REJECT performance claims measured under flags or assets that the "
            "daily-driver launcher does not set."
        ),
        "check": _kw(
            r"scoreboard is not the product", r"config drift between bench",
            r"daily driver reads engram from sata",
        ),
    },
    {
        "slug": "dead_config_flags",
        "category": "REGRESSION",
        "pattern": "dead or mutually exclusive feature flags",
        "triggers": [
            r"`?VJ_DS41_ZERO_HOST=1`? is \*\*dead\*\*",
            r"dead promoted flag",
            r"FUSE_ROUTER_GROUPS.*AQL_CONCURRENT_MOE.*mutually exclusive",
            r"mutually exclusive in code",
            r"RAGGED_SOL`? admission requires `?!dspark_on",
        ],
        "root_cause": (
            "Several promoted flags are dead or mutually exclusive: ZERO_HOST has "
            "no reader, VERIFY_ENGRAM_WARM is gated off by !zero_host, "
            "FUSE_ROUTER_GROUPS loses to AQL_CONCURRENT_MOE, and RAGGED_SOL needs "
            "!dspark_on."
        ),
        "rule_check": (
            "REJECT feature combination that sets mutually exclusive flags "
            "(FUSE_ROUTER_GROUPS + AQL_CONCURRENT_MOE) or relies on a dead flag."
        ),
        "check": _any(
            _flag_conflict("VJ_DS41_FUSE_ROUTER_GROUPS", "VJ_DS41_AQL_CONCURRENT_MOE"),
            _flag_conflict("FUSE_ROUTER_GROUPS", "AQL_CONCURRENT_MOE"),
            _kw(r"dead (?:promoted )?flag", r"mutually exclusive.*flag", r"VJ_DS41_ZERO_HOST"),
        ),
    },
    {
        "slug": "temperature_default_disables_policy",
        "category": "REGRESSION",
        "pattern": "default temperature 1.0 silently disables smart-exit policy",
        "triggers": [
            r"Server default temperature is 1\.0",
            r"Smart Exit V2, root rescue and round-policy V2 are all gated on `?temperature <= 0",
        ],
        "root_cause": (
            "With server default temperature 1.0 and no sampled opt-in, smart exit "
            "V2, root rescue and round-policy V2 switch off silently."
        ),
        "rule_check": (
            "REJECT policy evaluation that assumes smart-exit/rescue/V2 are active "
            "at nonzero temperature without VJ_DS41_SPEC_SAMPLED."
        ),
        "check": _kw(r"temperature\s*(?:=|:)\s*1\.0", r"default temperature.*1\.0", r"temperature <= 0.*switch off"),
    },
    # ---------------------------------------------------------------- PARITY
    {
        "slug": "slot_parity_mismatch",
        "category": "PARITY",
        "pattern": "multi-slot live run reports slot parity mismatch",
        "triggers": [r"slot parity mismatch", r"mismatches?.*prose.*code.*technical"],
        "root_cause": (
            "The 4-slot live arm produced mismatched output on prose, code, "
            "technical and repeat prompts and raised RuntimeError('slot parity "
            "mismatch')."
        ),
        "rule_check": (
            "REJECT multi-slot candidate on any reported slot parity mismatch or "
            "prompt output mismatch."
        ),
        "check": _any(
            _kw(r"slot parity mismatch"),
            {"kind": "field_in", "field": "parity", "bad": ["mismatch", "fail", "failed", "false"]},
        ),
    },
    {
        "slug": "lossless_output_mismatch",
        "category": "PARITY",
        "pattern": "live output differs from the lossless reference",
        "triggers": [
            r"output differs from the lossless reference",
            r"Prose64 clean/warm mismatch",
            r"mismatched.*Prose64_clean",
            r"not a lossless speedup",
            r"Do not promote INT8 as a lossless",
        ],
        "root_cause": (
            "INT8 and EP3 live arms failed lossless output comparison (Prose64 "
            "clean/warm mismatch), so they cannot be promoted as lossless speedups."
        ),
        "rule_check": (
            "REJECT any arm whose live output SHA differs from the lossless "
            "reference or whose clean/warm outputs disagree."
        ),
        "check": _any(
            _kw(r"output differs from the lossless", r"clean/warm mismatch", r"not a lossless"),
            {"kind": "field_in", "field": "lossless", "bad": [False, "false", "fail", "mismatch"]},
        ),
    },
    {
        "slug": "prefill_v2_sha_mismatch_unproven",
        "category": "PARITY",
        "pattern": "fast-prefill V2 token SHA mismatch, first divergence unproven",
        "triggers": [
            r"No exact first numerical divergence is identifiable",
            r"Do not waive the mismatch or call it a proven FITQ math defect",
            r"Best-supported classification: reduction order, provisional",
            r"output differs from the lossless reference.*Prefill",
        ],
        "root_cause": (
            "Prefill V2 logs show an output SHA mismatch but contain no first "
            "divergence; reduction order is provisional and the mismatch must not "
            "be waived or blamed on FITQ math without isolation replay."
        ),
        "rule_check": (
            "REJECT waiving a token SHA mismatch without identical-input replay "
            "isolating the first divergent stage and crossing 511/512/513."
        ),
        "check": _kw(
            r"no exact first numerical divergence", r"waive the mismatch",
            r"reduction order, provisional", r"sha\s+mismatch.*(?:waive|unproven)",
        ),
    },
    {
        "slug": "prefix_v2_capacity_not_granted",
        "category": "PARITY",
        "pattern": "FITQ V2 capacity not granted in live arm",
        "triggers": [
            r"FITQ V2 capacity not granted",
            r"requested 256, actual 32/64/32",
            r"128/256 is not guaranteed",
        ],
        "root_cause": (
            "The fast-prefill V2 arm requested 256 rows but the arena granted "
            "32/64/32; admission is capacity-limited and a larger grant is not a "
            "runtime disarm."
        ),
        "rule_check": (
            "REJECT any benchmark or promotion that assumes the requested M grant "
            "was admitted without checking per-rank actual grants."
        ),
        "check": _kw(r"fitq v2 capacity not granted", r"requested 256,? actual 32/64/32"),
    },
    {
        "slug": "hc_reload_corrupts_output_stream",
        "category": "PARITY",
        "pattern": "HC reload inside output-stream loop corrupts later streams",
        "triggers": [
            r"V4 reloaded HC inside the output-stream loop",
            r"later streams consumed new HC",
            r"snapshot all four old scalar streams",
        ],
        "root_cause": (
            "AR HC V4 reloaded HC inside the output-stream loop; after the first "
            "in-place store, later streams consumed new HC. One lane must snapshot "
            "all four old scalar streams."
        ),
        "rule_check": (
            "REJECT an output-stream loop that reloads HC or activation after an "
            "in-place store; snapshot the old values first."
        ),
        "check": _kw(r"reload\w* hc inside.*output", r"later streams consumed new hc"),
    },
    {
        "slug": "shared_row_mask_race",
        "category": "PARITY",
        "pattern": "shared row-mask race between waves",
        "triggers": [
            r"Removed a shared row-mask race",
            r"fastest wave could overwrite the previous batch's mask",
            r"retains its own copy",
        ],
        "root_cause": (
            "The fastest wave could overwrite the previous batch's shared row mask "
            "before other waves finished consuming it; each lane must retain its "
            "own copy."
        ),
        "rule_check": (
            "REJECT any wave-shared mask scratch reused across batches without "
            "per-wave copies or a proven barrier."
        ),
        "check": _kw(r"shared row[- ]mask race", r"overwrite the previous batch'?s mask"),
    },
    {
        "slug": "context_capacity_grid_excess",
        "category": "PARITY",
        "pattern": "score grid launched for full context capacity",
        "triggers": [
            r"launches for the entire configured context, not the visible prefix",
            r"grid_x = 256\*n_max",
            r"6,815,744 WGs per token per rank",
            r"stale small grid silently leaves scores unwritten",
        ],
        "root_cause": (
            "Score kernels launch grid_x = 256*n_max for the configured context "
            "instead of the visible prefix; excess workgroups launch then return, "
            "and a stale small grid silently leaves scores unwritten."
        ),
        "rule_check": (
            "REJECT score dispatch that uses context-capacity grid without trimming "
            "to visible rows, or that patches position without patching grid."
        ),
        "check": _kw(
            r"grid_x\s*=\s*256\*n_max", r"entire configured context",
            r"stale small grid", r"6,?815,?744 wgs",
        ),
    },
    {
        "slug": "out_diff_verdict_miscompare",
        "category": "PARITY",
        "pattern": "full-buffer comparison of verdict tiles as FP32 rows",
        "triggers": [
            r"write_out=0`? writes tile verdicts, not an FP32 row",
            r"full-buffer comparison wrongly expected 40 and 60 verdict writes",
            r"each arm's active verdicts and poisoned tail separately",
        ],
        "root_cause": (
            "With write_out=0 the kernel writes tile verdicts, not FP32 rows; a "
            "full-buffer equality test falsely expected 40 and 60 writes to match."
        ),
        "rule_check": (
            "REJECT parity checks that compare inactive/tail buffers across arms "
            "when write_out=0 emits verdicts rather than rows."
        ),
        "check": _kw(r"write_out\s*=\s*0.*verdict", r"full[- ]buffer comparison.*verdict"),
    },
    {
        "slug": "async_spec_wrong_bonus_origin",
        "category": "PARITY",
        "pattern": "async CPU spec keys a continuation with wrong suffix origin",
        "triggers": [
            r"key validates the wrong continuation",
            r"match_suffix_ngram`? returns followers \*\*after\*\* the predicted verified block",
            r"fabricates `?confident=cached_n",
            r"Wrong suffix origin",
        ],
        "root_cause": (
            "The async worker matches followers after the predicted verified block "
            "but the host stamps the actual bonus on that result, so a cache hit "
            "can propose the wrong next token and bypass the governor."
        ),
        "rule_check": (
            "REJECT async-spec cache reuse unless the first predicted continuation "
            "equals the verified bonus and the tail is recomputed from history."
        ),
        "check": _kw(
            r"wrong suffix origin", r"keys? the wrong continuation",
            r"predicted continuation.*verified bonus",
        ),
    },
    {
        "slug": "stale_snapshot_or_cache_reuse",
        "category": "PARITY",
        "pattern": "stale snapshot/cache reuse across restore or cancel",
        "triggers": [
            r"rejects the stale snapshot",
            r"stale/misaligned \*\*proposal\*\*",
            r"stale legacy entry without a prediction",
            r"old compressed rows",
            r"stale row",
            r"cancelled epochs on take",
        ],
        "root_cause": (
            "Caches and snapshots can be reused after restore, cancel or prediction "
            "change unless bound to request, generation, position, revision, input "
            "and the actual compressed image."
        ),
        "rule_check": (
            "REJECT proposal that reuses cached predictions or restore snapshots "
            "without binding request/generation/position/revision and validating "
            "the compressed image."
        ),
        "check": _kw(
            r"stale snapshot", r"stale (?:proposal|cache|row|entry)",
            r"restore.*old compressed rows", r"cancel.*stale",
        ),
    },
    {
        "slug": "non_atomic_replica_update",
        "category": "PARITY",
        "pattern": "non-atomic replica update leaves device rows ahead of host state",
        "triggers": [
            r"Non-atomic replica update",
            r"leaves device rows ahead of `?resident/present",
            r"mark dirty before first upload",
        ],
        "root_cause": (
            "Failure after a subset of shortlist uploads leaves device rows ahead "
            "of resident/present; the next delta may be empty and reuse wrong rows."
        ),
        "rule_check": (
            "REJECT dynamic-shortlist updates that do not mark dirty before the "
            "first upload or block reuse after a partial failure."
        ),
        "check": _kw(r"non[- ]atomic replica update", r"device rows ahead of"),
    },
    {
        "slug": "mixed_format_bias_probe",
        "category": "PARITY",
        "pattern": "local-row bias format auto-detect skips mixed-format injection",
        "triggers": [
            r"removed the full[- ]image probe/explicit pack",
            r"auto-detects on each local gather",
            r"pack_bias_row`? rejected that injection",
            r"stale layout on skip",
        ],
        "root_cause": (
            "Local-only bias format detection misclassifies mixed-lattice tensors, "
            "rejects injection, and silently keeps the previous request's layout."
        ),
        "rule_check": (
            "REJECT per-local-row bias format probing; detect once per full bias "
            "tensor and fail or restore base on staging failure."
        ),
        "check": _kw(
            r"local.*bias format", r"full[- ]image.*probe", r"pack_bias_row.*reject",
        ),
    },
    {
        "slug": "parity_test_does_not_exercise_impl",
        "category": "PARITY",
        "pattern": "parity screen overwrites or skips the implementation being measured",
        "triggers": [
            r"W37 parity can miss a broken measured path",
            r"immediately overwrites its compact result",
            r"runner does not gate on the new implementation actually running",
            r"Only v2 compact/owners are compared",
        ],
        "root_cause": (
            "The W37 screen overwrote u3 v1 results before comparison and only "
            "checked generic markers, so a broken measured path could still report "
            "parity."
        ),
        "rule_check": (
            "REJECT parity screen that overwrites earlier-arm outputs, does not "
            "compare all measured arms, or does not verify the new implementation ran."
        ),
        "check": _kw(
            r"parity can miss a broken measured path", r"overwrites its compact result",
            r"does not gate on.*implementation actually running",
        ),
    },
    {
        "slug": "missing_verify_dispatch_in_live",
        "category": "PARITY",
        "pattern": "live arm missing expected dispatch symbol",
        "triggers": [r"missing dispatch: verify_combine_v5_i8", r"missing dispatch:"],
        "root_cause": (
            "The live INT8 arm never emitted verify_combine_v5_i8, so the intended "
            "path did not run."
        ),
        "rule_check": (
            "REJECT live arm whose summary reports a missing dispatch symbol or "
            "unreferenced expected kernels."
        ),
        "check": _kw(r"missing dispatch", r"missing.*verify_combine_v5_i8"),
    },
    # ---------------------------------------------------------------- WIRING
    {
        "slug": "mega_post_no_emitter",
        "category": "WIRING",
        "pattern": "MEGA post object has no host emitter or production caller",
        "triggers": [
            r"vj_ds41_verify_trunk_mega_post.*no emitter",
            r"no emitter\*\*",
            r"build_post_program.*no production caller",
            r"advertised savings count standalone packets including a nonexistent post fold",
        ],
        "root_cause": (
            "vj_ds41_verify_trunk_mega_post is conditionally loaded but has no "
            "emitter; build_post_program/valid_launch/step_packets_saved have no "
            "production caller, so advertised fold savings include a nonexistent packet."
        ),
        "rule_check": (
            "REJECT any claimed saving or enablement from an object/function with "
            "no emitter or production caller."
        ),
        "check": _kw(
            r"trunk_mega_post.*no emitter", r"no production caller",
            r"nonexistent post fold",
        ),
    },
    {
        "slug": "unlock1_not_dispatched",
        "category": "WIRING",
        "pattern": "Unlock 1 MEGA trunk path not dispatched",
        "triggers": [
            r"Unlock 1 does not dispatch post at all",
            r"Pre silently needs a separate SOL opt-in and misses the wide HC packets",
            r"fold_pre`? on cold, non-tree, non-prompt DS41 verify",
            r"Only `?fold_pre`? is called",
        ],
        "root_cause": (
            "Unlock 1 loads MEGA objects only under wide_verify||SOL_V2, calls only "
            "fold_pre for cold non-tree non-prompt M=2..12, and never dispatches post."
        ),
        "rule_check": (
            "REJECT Unlock-1/MEGA promotion unless the post fold has a production "
            "emitter and dispatch on the claimed M range."
        ),
        "check": _kw(r"unlock 1 does not dispatch", r"only fold_pre", r"misses the wide hc packets"),
    },
    {
        "slug": "unlock3_v2_manifest_mismatch",
        "category": "WIRING",
        "pattern": "Unlock 3 V2 object does not match SHA manifest",
        "triggers": [
            r"inspected V2 object does not match the SHA manifest",
            r"Passing the six new symbols through the ordinary resource/ABI gate does not clear",
            r"V2 is a selector, not a master switch",
        ],
        "root_cause": (
            "The inspected V2 prefill object did not match its SHA manifest, and V2 "
            "is a selector requiring signed T3, fast-prefill plan and multiple flags."
        ),
        "rule_check": (
            "REJECT Unlock-3/V2 promotion on manifest SHA mismatch or when the "
            "selector prerequisites (signed T3, fast prefill, T3 flag) are absent."
        ),
        "check": _kw(
            r"does not match the sha manifest", r"v2 is a selector, not a master switch",
        ),
    },
    {
        "slug": "kapatch_no_verify_patch",
        "category": "WIRING",
        "pattern": "GPU KAPATCH does not patch verify; synchronous host fallback remains",
        "triggers": [
            r"No verify patch",
            r"skip all verify stores yet report `?kStatusPatched",
            r"Real GPU submission path: yes\. Zero-host Draft.*Gate.*Verify: no",
            r"k_min=0`?, `?k_max",
            r"host never requires patch bits",
        ],
        "root_cause": (
            "KAPATCH submits rank 0 only, leaves verify_pkt_va/kernarg/offsets zero, "
            "reports patched without verify stores, and retains the full host "
            "round trip; it is not a zero-host Draft->Gate->Verify path."
        ),
        "rule_check": (
            "REJECT any claim of device Draft->Gate->Verify handoff unless verify "
            "slots, typed kernargs and patch bits are actually bound, written and "
            "consumed on all ranks."
        ),
        "check": _kw(
            r"no verify patch", r"zero-host draft.{0,20}gate.{0,20}verify: no",
            r"k_min\s*=\s*0", r"host never requires patch bits",
        ),
    },
    {
        "slug": "restore_overwrites_selectors",
        "category": "WIRING",
        "pattern": "W33 overlay restore overwrites new selector objects",
        "triggers": [
            r"W33 restore would overwrite all 12 new selectors",
            r"restore_w33_hsaco_overlay\.py`? is not limited",
            r"mixed bundle",
            r"old objects.*25,?165,?960 experts",
        ],
        "root_cause": (
            "restore_w33_hsaco_overlay.py maps by basename and overwrites all 12 new "
            "router selector objects; mixing old objects with the packed host "
            "decodes E=136/pitch=384 as 25,165,960 experts."
        ),
        "rule_check": (
            "REJECT deployment where the restore script or a mixed host/object set "
            "can install old selectors after candidate objects."
        ),
        "check": _kw(
            r"restore_w33_hsaco_overlay", r"overwrite all 12 new selectors",
            r"mixed bundle", r"old objects.*25,?165,?960",
        ),
    },
    {
        "slug": "trunk_mega_guard_rejects_valid_m",
        "category": "WIRING",
        "pattern": "TRUNK_MEGA guard silently drops valid M=2..6 work",
        "triggers": [
            r"TRUNK_MEGA guard silently drops valid work",
            r"post returns without computing for M=2–6",
            r"calls `?supported\(f, 12\)`? instead",
            r"host-selected/device-rejected for every M=2–6",
        ],
        "root_cause": (
            "Host admits M=2..6 via supported(f,m) but the device guard tests "
            "supported(f,12), so the post kernel returns without computing and "
            "silently drops HC updates."
        ),
        "rule_check": (
            "REJECT fused packet whose host selector predicate differs from the "
            "device guard predicate, or that can return without computing for an "
            "admitted M."
        ),
        "check": _kw(
            r"trunk_mega guard silently drops", r"supported\(f,\s*12\)",
            r"host-selected/device-rejected",
        ),
    },
    {
        "slug": "validated_position_replay_ignores_failure",
        "category": "WIRING",
        "pattern": "cached position replay ignores validation failure",
        "triggers": [
            r"cached `?Patch::Position`? replay ignores it",
            r"Rejection leaves old packet bytes intact",
        ],
        "root_cause": (
            "A validation-returning patch path leaves old packet bytes intact when "
            "replayed from cache, unlike the non-cached path."
        ),
        "rule_check": (
            "REJECT patch/replay path that ignores a failed validation result and "
            "leaves stale packet bytes bound."
        ),
        "check": _kw(r"patch::position.*ignores", r"rejection leaves old packet bytes"),
    },
    {
        "slug": "engram_override_semantic_validation",
        "category": "WIRING",
        "pattern": "Engram override validates byte extents only, not tensor identity",
        "triggers": [
            r"Engram override accepts semantically invalid tensors",
            r"checks file size and any two matching byte extents",
            r"wrong: XYZ\[1\]",
            r"Compare both descriptors against trusted manifest",
        ],
        "root_cause": (
            "The Engram overlay host checks file size and two matching byte extents "
            "but not tensor identity, dtype or geometry, so a renamed/retyped shard "
            "is consumed as packed weights."
        ),
        "rule_check": (
            "REJECT overlay acceptance that does not compare tensor name, dtype, "
            "shape and byte counts against the trusted manifest."
        ),
        "check": _kw(
            r"engram override accepts semantically invalid", r"wrong: xyz",
            r"not tensor identity, dtype or geometry",
        ),
    },
    {
        "slug": "flag_absent_from_template_cache_key",
        "category": "WIRING",
        "pattern": "hot toggle flag absent from template cache key",
        "triggers": [
            r"flag is absent from `?Ds41VerifyTemplateCache::Key",
            r"not a reachable warm-toggle alias",
            r"read at backend load and replica setup, not by",
        ],
        "root_cause": (
            "The retile flag is read at backend load/replica setup and is absent "
            "from Ds41VerifyTemplateCache::Key; it is not a warm-toggle alias."
        ),
        "rule_check": (
            "REJECT treating a load-time flag as a runtime hot toggle unless it is "
            "part of the template cache key."
        ),
        "check": _kw(r"absent from.*templatecache::key", r"warm-toggle alias"),
    },
    {
        "slug": "multislot_literal_off_behavior_changed",
        "category": "WIRING",
        "pattern": "feature flag OFF path changes caller-visible behavior",
        "triggers": [
            r"Literal OFF scheduler behavior changed",
            r"unconditionally changes the caller-visible `?submit",
        ],
        "root_cause": (
            "The multi-slot scheduler change alters rejection reasons for prefix_hit "
            "even when the flag is literally OFF."
        ),
        "rule_check": (
            "REJECT a feature patch that changes caller-visible behavior when its "
            "flag is OFF."
        ),
        "check": _kw(r"literal off.*behavior changed", r"changes the caller-visible submit"),
    },
    {
        "slug": "manifest_object_missing_or_stale",
        "category": "WIRING",
        "pattern": "manifest references missing/stale HSACO or unlisted object",
        "triggers": [
            r"does not exist\. `?CMakeLists\.txt",
            r"manifest.*verify exited 1",
            r"no entry\*\*",
            r"unlisted V6",
            r"literal seven-name run failed",
        ],
        "root_cause": (
            "Manifest/listing mismatches (missing verify_wob_moe.hsaco, unlisted V6 "
            "object, stale FITQ entry) break the strict gate even when resources pass."
        ),
        "rule_check": (
            "REJECT build/promotion when an HSACO manifest object is missing, "
            "unlisted, stale or fails manifest --verify."
        ),
        "check": _kw(
            r"literal seven-name run failed", r"unlisted v6", r"manifest.*exited 1",
            r"does not exist.*cmakelists",
        ),
    },
    {
        "slug": "dynamic_shortlist_format_regression",
        "category": "WIRING",
        "pattern": "dynamic shortlist regressed full-vocabulary Markov packing",
        "triggers": [
            r"Regressed Markov packing / stale layout on skip",
            r"full-vocabulary Markov format fix was removed",
            r"full-vocabulary format detection once per bias tensor",
            r"existing checked publish",
        ],
        "root_cause": (
            "Commit 3286b47 removed full-image probing and explicit pack, so mixed "
            "lattices skip injection and leave the previous request's layout."
        ),
        "rule_check": (
            "REJECT shortlist change that removes full-vocabulary format detection "
            "or leaves a stale layout after a skipped update."
        ),
        "check": _kw(
            r"markov format fix was removed", r"regressed markov packing",
            r"full-vocabulary format detection", r"stale layout on skip",
        ),
    },
    {
        "slug": "fused_bias_export_scratch_overrun",
        "category": "WIRING",
        "pattern": "fused Markov bias export overruns logical scratch allocation",
        "triggers": [
            r"fused Markov bias export overruns its logical scratch allocation",
            r"overruns of 42,?752/42,?496 bytes",
            r"requires 43,?776 bytes, rank 2 requires 43,?520",
        ],
        "root_cause": (
            "Fused Markov bias export binds an allocation 1,024 B where the 32K "
            "fixture requires 43,520-43,776 B, overrunning by ~42.5 KB and "
            "possibly causing the silicon timeout."
        ),
        "rule_check": (
            "REJECT any fused Markov bias export whose bound scratch VA extent is "
            "smaller than the layout's required bytes."
        ),
        "check": _kw(
            r"bias export overruns", r"overruns? of 42,?752",
            r"requires 43,?776",
        ),
    },
]


# ---------------------------------------------------------------------------
# Discovery and text utilities
# ---------------------------------------------------------------------------

def discover_target_files() -> List[str]:
    """Return sorted target files under w28..w38 plus the optional ledger."""
    roots: List[str] = []
    for pat in ("s3_lanes_w2[89]*", "s3_lanes_w3[0-8]*"):
        roots.extend(sorted(glob.glob(os.path.join(ROOT, pat))))
    found: List[str] = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                if name in TARGET_BASENAMES:
                    found.append(os.path.join(dirpath, name))
    if os.path.isfile(LEDGER_PATH):
        found.append(LEDGER_PATH)
    # Stable, unique sorted list.
    return sorted(set(found))


def read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def normalize_for_match(text: str) -> str:
    """Strip markdown decoration but preserve words/numbers/punctuation."""
    text = text.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2212", "-").replace("\u00a0", " ")
    text = re.sub(r"`", "", text)
    text = re.sub(r"\*\*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    out: List[str] = []
    # Split on blank lines, line breaks and markdown bullet boundaries first so
    # adjacent list items are not glued into one sentence.
    for line in re.split(r"\n+", text):
        line = re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", "", line)
        line = normalize_for_match(line)
        if not line:
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`A-Z])", line):
            s = s.strip(" -*\t")
            if len(s) >= 25:
                out.append(s)
    return out


def file_rank(path: str) -> Tuple[int, int, str]:
    """Prefer the latest wave / most specific document when duplicates say the same thing."""
    m = re.search(r"s3_lanes_w(\d+)", path)
    wave = int(m.group(1)) if m else 0
    # Higher wave first; shorter path first; then lexical.
    return (-wave, len(path), path)


def rel_source(path: str) -> str:
    return path.replace(ROOT + "/", "")


def make_doc_id(path: str) -> str:
    return hashlib.sha256(os.path.abspath(path).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def summary_text(path: str) -> str:
    """Render a summary.json into searchable text and structured failures."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return ""
    lines: List[str] = []
    verdict = data.get("verdict")
    if verdict:
        lines.append(f"verdict {verdict}")
    err = data.get("error")
    if err:
        lines.append(f"error {err}")
    for key in ("failures", "mismatches"):
        vals = data.get(key)
        if isinstance(vals, list):
            for v in vals:
                lines.append(f"{key} {v}")
        elif vals:
            lines.append(f"{key} {vals}")
    for arm in data.get("arms", []) if isinstance(data.get("arms"), list) else []:
        name = arm.get("name", "arm")
        if arm.get("rc") not in (None, 0):
            lines.append(f"arm {name} rc {arm.get('rc')}")
        if arm.get("error"):
            lines.append(f"arm {name} error {arm['error']}")
    for res in data.get("results", []) if isinstance(data.get("results"), list) else []:
        if not res.get("ok", True):
            lines.append(f"result {res.get('name')} FAIL")
        if res.get("sha_status") not in (None, "MATCH", "NOREF"):
            lines.append(f"result {res.get('name')} sha_status {res.get('sha_status')} mismatch")
    return "\n".join(lines)


def collect_matches(docs: Sequence[Tuple[str, str]]) -> Dict[str, Dict[str, Any]]:
    """Match CATALOG triggers against unique documents.

    Returns slug -> {best_source, occurrences, also_seen_in, evidence}.
    """
    matched: Dict[str, Dict[str, Any]] = {}
    for cat in CATALOG:
        slug = cat["slug"]
        compiled = [re.compile(p, re.IGNORECASE) for p in cat["triggers"]]
        hits: List[Tuple[str, str]] = []
        for path, text in docs:
            norm = normalize_for_match(text)
            for rx in compiled:
                m = rx.search(norm)
                if m:
                    start = max(0, m.start() - 120)
                    end = min(len(norm), m.end() + 220)
                    evidence = norm[start:end].strip()
                    hits.append((path, evidence))
                    break
        if not hits:
            continue
        hits.sort(key=lambda item: file_rank(item[0]))
        best_path, best_evidence = hits[0]
        seen_paths: List[str] = []
        for p, _ in hits:
            rp = rel_source(p)
            if rp not in seen_paths:
                seen_paths.append(rp)
        matched[slug] = {
            "best_source": best_path,
            "evidence": best_evidence[:360],
            "occurrences": len(hits),
            "also_seen_in": seen_paths[:6],
        }
    return matched


# Generic fallback for explicit negative statements not covered by the catalog.
# Only explicit dead-end statements qualify for generic extraction.  Broad
# negative words (spill, stale, fail) are handled by the curated catalog so
# generic output cannot pick up positive statements such as "zero spills".
GENERIC_NEG = re.compile(
    r"(?:\b(?:was|were|is|are)\s+(?:reverted|discarded)\b|"
    r"^(?:[^:]{0,24}:\s*)?(?:Reverted|Discarded)\b|"
    r"\bno emitter\b|\bno production caller\b|\bnot dispatched\b|"
    r"\bdead flag\b|\bno reader anywhere\b|\bdead\s*:\s*no reader\b|"
    r"\bno host (?:emitter|caller)\b|"
    r"\bnever (?:called|dispatched|consumed|enters|reaches|executes|runs)\b)",
    re.IGNORECASE,
)
GENERIC_TECH = re.compile(
    r"\b(vgpr|sgpr|lds|scratch|spill|hsaco|kernel|packet|aql|bar0|barrier|"
    r"kfd|parity|sha|token|grid|warp|wave|flag|emitter|dispatch|caller|"
    r"cache|slot|ring|queue|manifest|guard|kernarg|abi|reduc(?:e|tion)|"
    r"atomic|workgroup|wg|aql|fence|engram|shortlist|markov|lane|wavefront|"
    r"layout|header|status|scrub|prefill|verify|decode|tool)\b",
    re.IGNORECASE,
)
GENERIC_SKIP = re.compile(
    r"(no GPU(?: run)?|read[- ]only|not performed|not run|no device|"
    r"CPU[- ]only|syntax[- ]only|no silicon|privacy_audit|readme|"
    r"compiled? with -Werror|no warnings|exit(?:ed)? 0|passed)\b",
    re.IGNORECASE,
)


def _keywords_for_signature(sentence: str, limit: int = 5) -> List[str]:
    stop = {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
        "that", "this", "is", "are", "was", "were", "be", "been", "it", "its",
        "as", "at", "by", "from", "not", "no", "but", "if", "then", "than",
        "only", "all", "any", "can", "could", "would", "should", "must", "has",
        "have", "had", "do", "does", "did", "into", "they", "their", "them",
        "without", "after", "before", "when", "where", "which", "while", "also",
        "one", "two", "more", "most", "very", "still", "some", "such", "each",
    }
    words = re.findall(r"[A-Za-z][A-Za-z0-9_+-]{2,}", sentence.lower())
    out: List[str] = []
    for w in words:
        if w in stop or len(w) < 4:
            continue
        if w not in out:
            out.append(w)
        if len(out) >= limit:
            break
    return out


def _tokens_for_dedup(text: str) -> set:
    return {
        w for w in re.findall(r"[a-z0-9_]+", text.lower())
        if len(w) > 3
    }


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def classify_generic(sentence: str) -> str:
    low = sentence.lower()
    scores: Counter = Counter()
    # (keyword, weight); stronger evidence words dominate generic mentions.
    table = {
        "HANG": [("deadlock", 4), ("hang", 4), ("hung", 4), ("timeout", 3),
                 ("stuck", 3), ("spin barrier", 3), ("quarantine", 2),
                 ("poison", 2), ("wait_idle", 2), ("forever", 2), ("drain", 1)],
        "ISA_HAZARD": [("vgpr", 3), ("sgpr", 2), ("spill", 3), ("scratch", 3),
                       ("lds", 3), ("x4/wait", 2), ("s_bfe", 3), ("register", 1),
                       ("wave", 1), ("isa ", 2), ("flat ", 1)],
        "PARITY": [("parity", 3), ("mismatch", 3), (" sha", 3), ("corrupt", 3),
                   ("stale", 2), ("race", 2), ("differ", 2), ("wrong", 2),
                   ("off-by-one", 3), ("overwrite", 2), ("replay", 2),
                   ("token", 1)],
        "WIRING": [("emitter", 4), ("dispatch", 3), ("caller", 4), ("manifest", 3),
                   ("dead flag", 4), ("unused", 3), ("absent", 2),
                   ("no reader", 4), ("never called", 4), ("never consumed", 4),
                   ("never enters", 3), ("not dispatched", 4), ("flag", 1),
                   ("missing", 2), ("selector", 2)],
        "REGRESSION": [("regress", 3), ("reverted", 3), ("revert", 3),
                       ("discarded", 3), ("discard", 3), ("slower", 3),
                       ("fell", 2), ("dropped", 2), ("tok/s", 2),
                       ("rejected", 2), ("failed", 2), ("do not promote", 4),
                       ("worse", 2), ("cost", 1)],
    }
    for cat, pairs in table.items():
        for kw, weight in pairs:
            if kw in low:
                scores[cat] += weight
    if not scores:
        return "REGRESSION"
    # Deterministic tie-break favors the more specific category order.
    order = {"PARITY": 4, "WIRING": 3, "ISA_HAZARD": 2, "HANG": 1, "REGRESSION": 0}
    return max(scores, key=lambda c: (scores[c], order.get(c, 0)))


def generic_fallback(
    docs: Sequence[Tuple[str, str]],
    already_slugs: set,
    cap: int = 24,
) -> List[Dict[str, Any]]:
    """Extract explicit negative sentences not covered by CATALOG triggers."""
    candidates: List[Tuple[str, str, str]] = []  # (category, sentence, path)
    seen_sigs: List[set] = []
    all_triggers = [
        re.compile(p, re.IGNORECASE)
        for cat in CATALOG for p in cat["triggers"]
    ]
    for path, text in docs:
        for sent in split_sentences(text):
            if not (45 <= len(sent) <= 320):
                continue
            if not GENERIC_NEG.search(sent) or not GENERIC_TECH.search(sent):
                continue
            if GENERIC_SKIP.search(sent):
                continue
            if any(rx.search(sent) for rx in all_triggers):
                continue
            # Avoid table rows that are just restatements of measurements.
            if sent.count("|") >= 3:
                continue
            cat = classify_generic(sent)
            sig = _tokens_for_dedup(sent)
            if len(sig) < 5:
                continue
            if any(_jaccard(sig, old) >= 0.82 for old in seen_sigs):
                continue
            seen_sigs.append(sig)
            candidates.append((cat, sent, path))
    # Prefer explicit reverted/discarded/do-not-promote sentences.
    weight = re.compile(r"\b(revert|discard|do not promote|never|dead|no emitter|mismatch|hang|deadlock|spill|scratch)\b", re.IGNORECASE)
    candidates.sort(key=lambda item: (0 if weight.search(item[1]) else 1, file_rank(item[2])))
    out: List[Dict[str, Any]] = []
    for cat, sent, path in candidates:
        if len(out) >= cap:
            break
        kws = _keywords_for_signature(sent, 5)
        if not kws:
            continue
        slug = "auto_" + "_".join(kws[:3])
        if slug in already_slugs:
            continue
        already_slugs.add(slug)
        root = sent if len(sent) <= 260 else sent[:257].rstrip() + "..."
        pattern = "auto: " + " / ".join(kws[:4])
        rule_check = (
            "REJECT proposal matching dead-end signature: "
            + " AND ".join(kws[:4])
        )
        out.append({
            "slug": slug,
            "category": cat,
            "pattern": pattern,
            "root_cause": root,
            "source_file": rel_source(path),
            "evidence": sent[:360],
            "occurrences": 1,
            "also_seen_in": [rel_source(path)],
            "rule_check": rule_check,
            "check": {
                "kind": "keywords_all",
                "patterns": [re.escape(k) for k in kws[:4]],
            },
            "_auto": True,
        })
    return out


def extract_rules(target_files: Optional[Sequence[str]] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    files = list(target_files) if target_files is not None else discover_target_files()
    # Deduplicate by content hash so copied trees (work/check/base/src/tree)
    # contribute one canonical rule/source.
    by_hash: Dict[str, str] = {}
    for path in sorted(files, key=file_rank):
        if path.endswith("summary.json"):
            text = summary_text(path)
        else:
            text = read_text(path)
        if not text.strip():
            continue
        h = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
        # For summary.json include path hash to keep distinct arms? Content
        # duplicates are still deduped; identical summaries add nothing.
        if h not in by_hash:
            by_hash[h] = path
    unique_paths = sorted(by_hash.values(), key=file_rank)
    docs: List[Tuple[str, str]] = []
    for path in unique_paths:
        text = summary_text(path) if path.endswith("summary.json") else read_text(path)
        if text.strip():
            docs.append((path, text))

    matches = collect_matches(docs)
    rules: List[Dict[str, Any]] = []
    for cat in CATALOG:
        slug = cat["slug"]
        m = matches.get(slug)
        if not m:
            continue
        rules.append({
            "slug": slug,
            "category": cat["category"],
            "pattern": cat["pattern"],
            "root_cause": cat["root_cause"],
            "source_file": rel_source(m["best_source"]),
            "evidence": m["evidence"],
            "occurrences": m["occurrences"],
            "also_seen_in": m["also_seen_in"],
            "rule_check": cat["rule_check"],
            "check": cat["check"],
        })

    already = {r["slug"] for r in rules}
    rules.extend(generic_fallback(docs, already))

    # Deduplicate by (category, normalized pattern/root) in case catalog and
    # generic produce overlapping concepts.
    deduped: List[Dict[str, Any]] = []
    seen_keys = set()
    for r in rules:
        key = (r["category"], re.sub(r"[^a-z0-9]+", " ", r["pattern"].lower()).strip())
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(r)

    # Deterministic IDs grouped by category.
    deduped.sort(key=lambda r: (CATEGORY_ORDER.get(r["category"], 99), r["pattern"].lower()))
    counters: Counter = Counter()
    final: List[Dict[str, Any]] = []
    for r in deduped:
        cat = r["category"]
        counters[cat] += 1
        rid = f"NE-{cat}-{counters[cat]:03d}"
        item: Dict[str, Any] = {
            "id": rid,
            "category": cat,
            "pattern": r["pattern"],
            "root_cause": r["root_cause"],
            "source_file": r["source_file"],
            "rule_check": r["rule_check"],
            "check": r["check"],
            "occurrences": r.get("occurrences", 1),
            "evidence": r.get("evidence", r["root_cause"]),
        }
        # Keep also_seen_in short and excluding the primary source.
        also = [p for p in r.get("also_seen_in", []) if p != r["source_file"]]
        if also:
            item["also_seen_in"] = also[:5]
        if r.get("_auto"):
            item["auto_extracted"] = True
        final.append(item)

    stats = {
        "files_scanned": len(files),
        "unique_documents": len(docs),
        "catalog_matched": len(matches),
        "generic_extracted": sum(1 for r in final if r.get("auto_extracted")),
        "rules_total": len(final),
        "by_category": dict(Counter(r["category"] for r in final)),
        "ledger_present": os.path.isfile(LEDGER_PATH),
    }
    return final, stats


def build_db(rules: Sequence[Dict[str, Any]], stats: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema": "vegajet-negative-evidence/v1",
        "generated_by": "harvest_negative_evidence.py",
        "offline": True,
        "domains": [
            p for p in (
                rel_source(ROOT + "/s3_lanes_w28") + "* .. s3_lanes_w38*",
                rel_source(LEDGER_PATH) if os.path.isfile(LEDGER_PATH) else None,
            ) if p
        ],
        "ledger": {
            "path": LEDGER_PATH,
            "present": os.path.isfile(LEDGER_PATH),
        },
        "categories": list(CATEGORIES),
        "stats": stats,
        "rules": list(rules),
    }


# ---------------------------------------------------------------------------
# Proposal checking
# ---------------------------------------------------------------------------

FIELD_ALIASES: Dict[str, Sequence[str]] = {
    "vgpr": ("vgpr", "vgpr_max", "vgpr_count", "vgprs", "max_vgpr", "vgpr_max_count"),
    "sgpr": ("sgpr", "sgpr_max", "sgpr_count", "sgprs", "max_sgpr"),
    "spills": ("spills", "spill", "vgpr_spills", "sgpr_spills", "spill_count", "num_spills"),
    "scratch_bytes": ("scratch_bytes", "scratch", "private_bytes", "private_scratch", "private_scratch_bytes", "scratch_b"),
    "lds_bytes": ("lds_bytes", "lds", "lds_b", "shared_bytes", "lds_size"),
    "text_bytes": ("text_bytes", "text", "text_b", "code_bytes", "code_size"),
    "x4_per_wait": ("x4_per_wait", "x4_wait", "x4_wait_ratio", "x4_over_wait", "x4_waits"),
    "tok_s_delta_pct": ("tok_s_delta_pct", "tok_s_delta", "throughput_delta_pct", "speedup_pct"),
    "lossless": ("lossless", "lossless_gate", "is_lossless"),
    "parity": ("parity", "parity_status", "verdict", "result"),
    "vgpr_limit": ("vgpr_limit", "max_vgpr", "vgpr_cap"),
}


def _iter_kv(obj: Any, prefix: str = "") -> Iterable[Tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            yield key, v
            yield from _iter_kv(v, key)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _iter_kv(v, f"{prefix}[{i}]")


def _flatten_values(proposal: Any) -> Tuple[Dict[str, List[Any]], str]:
    fields: Dict[str, List[Any]] = {}
    for key, val in _iter_kv(proposal):
        short = key.split(".")[-1].lower().replace("-", "_")
        short = re.sub(r"\[\d+\]$", "", short)
        fields.setdefault(short, []).append(val)
    haystack = json.dumps(proposal, sort_keys=True, ensure_ascii=False).lower()
    # Add readable text fields if present.
    if isinstance(proposal, dict):
        for tk in ("description", "summary", "text", "proposal", "notes", "reason"):
            v = proposal.get(tk)
            if isinstance(v, str):
                haystack += "\n" + v.lower()
    return fields, haystack


def _get_number(fields: Dict[str, List[Any]], name: str) -> Optional[float]:
    names = [name] + list(FIELD_ALIASES.get(name, ()))
    for alias in names:
        for val in fields.get(alias, []):
            if isinstance(val, bool):
                continue
            if isinstance(val, (int, float)):
                return float(val)
            if isinstance(val, str):
                m = re.search(r"-?\d+(?:\.\d+)?", val)
                if m:
                    return float(m.group(0))
    return None


def _get_boolish(fields: Dict[str, List[Any]], name: str) -> Optional[Any]:
    names = [name] + list(FIELD_ALIASES.get(name, ()))
    for alias in names:
        if alias in fields:
            return fields[alias][0]
    return None


def _flag_set(proposal: Dict[str, Any], haystack: str) -> set:
    flags: set = set()
    if isinstance(proposal.get("flags"), dict):
        for k, v in proposal["flags"].items():
            if v not in (False, 0, "0", "false", "off", None):
                flags.add(str(k).upper())
    # Also parse KEY=1 style occurrences in free text.
    for m in re.finditer(r"\b(VJ_[A-Z0-9_]+|VEGAJET_[A-Z0-9_]+)\s*=\s*([^\s,;\"']+)", haystack):
        if m.group(2).strip('"\'') not in ("0", "false", "off"):
            flags.add(m.group(1).upper())
    for m in re.finditer(r"\b([A-Z][A-Z0-9_]{4,})\b", haystack):
        token = m.group(1)
        if any(token.endswith(sfx) for sfx in ("_MOE", "_ROUTER_GROUPS", "_CONCURRENT_MOE", "_ZERO_HOST")):
            # Only count as a flag if it looks enabled in text; bare mentions
            # should not trigger a conflict unless paired with =1.
            pass
    return flags


def _eval_clause(clause: Dict[str, Any], fields: Dict[str, List[Any]], haystack: str, proposal: Any) -> Tuple[bool, str]:
    kind = clause.get("kind")
    if kind == "keywords":
        pats = clause.get("patterns", [])
        for pat in pats:
            if re.search(pat, haystack, re.IGNORECASE):
                return True, f"matches forbidden pattern /{pat}/"
        return False, ""
    if kind == "keywords_all":
        pats = clause.get("patterns", [])
        missing = [p for p in pats if not re.search(p, haystack, re.IGNORECASE)]
        if pats and not missing:
            return True, "matches all dead-end signature tokens: " + ", ".join(pats)
        return False, ""
    if kind == "threshold":
        field = clause["field"]
        op = clause["op"]
        value = float(clause["value"])
        num = _get_number(fields, field)
        if num is not None:
            ok = (
                (op == ">" and num > value)
                or (op == ">=" and num >= value)
                or (op == "<" and num < value)
                or (op == "<=" and num <= value)
                or (op == "==" and num == value)
            )
            if ok:
                return True, f"{field}={num:g} violates {field} {op} {value:g}"
        for pat in clause.get("keywords", []):
            if re.search(pat, haystack, re.IGNORECASE):
                return True, f"text reports {field} violation (/{pat}/)"
        return False, ""
    if kind == "flag_conflict":
        flags = _flag_set(proposal if isinstance(proposal, dict) else {}, haystack)
        wanted = [f.upper() for f in clause.get("flags", [])]
        if wanted and all(w in flags for w in wanted):
            return True, "conflicting enabled flags: " + ", ".join(wanted)
        return False, ""
    if kind == "field_in":
        field = clause["field"]
        val = _get_boolish(fields, field)
        bad = clause.get("bad", [])
        if val is not None:
            norm = val.lower() if isinstance(val, str) else val
            for b in bad:
                bn = b.lower() if isinstance(b, str) else b
                if norm == bn:
                    return True, f"{field}={val!r} is a failing value"
        return False, ""
    if kind == "all":
        reasons = []
        for sub in clause.get("clauses", []):
            hit, reason = _eval_clause(sub, fields, haystack, proposal)
            if not hit:
                return False, ""
            reasons.append(reason)
        return True, "; ".join(reasons)
    if kind == "any":
        for sub in clause.get("clauses", []):
            hit, reason = _eval_clause(sub, fields, haystack, proposal)
            if hit:
                return True, reason
        return False, ""
    return False, ""


def check_proposal(db: Dict[str, Any], proposal: Any) -> Dict[str, Any]:
    fields, haystack = _flatten_values(proposal)
    violations: List[Dict[str, Any]] = []
    for rule in db.get("rules", []):
        check = rule.get("check")
        if not check:
            # Fall back to a conservative keyword search on pattern words.
            continue
        hit, reason = _eval_clause(check, fields, haystack, proposal)
        if hit:
            violations.append({
                "rule_id": rule["id"],
                "category": rule["category"],
                "pattern": rule["pattern"],
                "reason": reason,
                "rule_check": rule["rule_check"],
                "source_file": rule["source_file"],
            })
    return {
        "proposal": (
            (proposal.get("id") or proposal.get("name"))
            if isinstance(proposal, dict) else None
        ),
        "verdict": "REJECT" if violations else "PASS",
        "violation_count": len(violations),
        "violations": violations,
        "rules_evaluated": len(db.get("rules", [])),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_db(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_DB, help="output DB JSON path")
    parser.add_argument("--db", default=None, help="DB path to use for --check-proposal")
    parser.add_argument("--check-proposal", metavar="FILE.json", default=None,
                        help="check a proposal JSON against the negative-evidence DB")
    parser.add_argument("--json", action="store_true", help="machine-readable output for --check-proposal")
    parser.add_argument("--stats", action="store_true", help="print harvest stats")
    args = parser.parse_args(argv)

    if args.check_proposal:
        proposal_path = args.check_proposal
        db_path = args.db or args.out
        if not os.path.isfile(db_path):
            print(f"error: negative evidence DB not found at {db_path}; run harvest first", file=sys.stderr)
            return 2
        try:
            db = load_db(db_path)
            with open(proposal_path, "r", encoding="utf-8") as fh:
                proposal = json.load(fh)
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        result = check_proposal(db, proposal)
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=False))
        else:
            print(f"proposal: {result['proposal']}")
            print(f"verdict: {result['verdict']} ({result['violation_count']} violation(s), {result['rules_evaluated']} rules evaluated)")
            for v in result["violations"]:
                print(f"  - {v['rule_id']} [{v['category']}] {v['pattern']}: {v['reason']}")
                print(f"      check: {v['rule_check']}")
        return 0 if result["verdict"] == "PASS" else 1

    rules, stats = extract_rules()
    db = build_db(rules, stats)
    out_path = args.out
    if out_path != "-":
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(db, fh, indent=2, sort_keys=False)
            fh.write("\n")
        os.replace(tmp, out_path)
    else:
        print(json.dumps(db, indent=2, sort_keys=False))
    if args.stats or out_path != "-":
        print(f"wrote {len(rules)} rules from {stats['unique_documents']} unique documents "
              f"({stats['files_scanned']} files scanned) -> {out_path}" if out_path != "-" else "")
        print("by category: " + ", ".join(f"{k}={v}" for k, v in sorted(stats["by_category"].items())))
        print(f"catalog_matched={stats['catalog_matched']} generic_extracted={stats['generic_extracted']} "
              f"ledger_present={stats['ledger_present']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
