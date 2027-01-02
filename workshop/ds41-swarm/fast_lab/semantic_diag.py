#!/usr/bin/env python3
"""Shared KernelPro-style deterministic semantic bottleneck tagger for gfx906 (3x MI50).

Translates raw VGPR/LDS/text/ISA/PMC/timing numbers into actionable tags + prescriptions
BEFORE any LLM sees them (KernelPro 2026: +125% speedup over raw counters).
"""
from __future__ import annotations

from typing import Any, Dict, List


def diagnose_bottlenecks(
    metrics: Dict[str, Any],
    *,
    max_vgpr: int = 40,
    sol_floor_us: float = 0.0,
    peak_gbs: float = 841.0,
) -> List[str]:
    """Return deterministic semantic bottleneck tags with concrete prescriptions."""
    tags: List[str] = []
    vgpr = int(metrics.get("vgpr") or 0)
    lds = int(metrics.get("lds") or 0)
    text = int(metrics.get("text") or 0)
    scratch = int(metrics.get("scratch") or 0)
    flat_ops = int(metrics.get("flat_ops") or 0)
    x4w = float(metrics.get("x4_per_wait") or 0.0)
    us = metrics.get("us")
    gbs = metrics.get("gbs")
    bar0_us = float(metrics.get("bar0_us") or 0.0)
    slc_on_barrier = bool(metrics.get("slc_on_barrier") or False)
    pmc = metrics.get("pmcs") or {}

    if scratch > 0:
        tags.append(f"SCRATCH_SPILL({scratch}B->cut_live_regs_or_unroll_1)")
    if flat_ops > 0:
        tags.append(f"FLAT_AS0_LOAD({flat_ops}->use_address_space1_MUBUF)")
    if text >= 22528:
        tags.append(f"L1I_BOXED(.text={text}B>22KB->split_or_unroll_1)")
    elif text >= 16384:
        tags.append(f"L1I_PRESSURE(.text={text}B>=16KB->avoid_unroll_bloat)")
    if vgpr > max_vgpr:
        tags.append(f"VGPR_CAPPED({vgpr}>{max_vgpr}->shrink_live_set_to_6w)")
    elif 0 < vgpr <= 24:
        tags.append("40W_CLIFF(<=24V/10w_SIMD->pad_1664B_LDS_or_target_5-6w)")
    if lds > 16384:
        tags.append(f"LDS_CLIFF({lds}B>16KB->cuts_4WGs/CU)")
    if 0.0 < x4w < 1.5:
        tags.append(f"LOW_X4_WAIT({x4w:.2f}<1.5->batch_2deep_b128_loads)")
    if slc_on_barrier:
        tags.append("SLC_L2_BYPASS(drop_slc_on_barriers_and_activations)")
    if bar0_us > 14.0:
        tags.append(f"BAR0_WAIT({bar0_us:.1f}us>14us->overlap_push_in_epilogue)")

    if pmc:
        waves = float(pmc.get("SQ_WAVES") or 0)
        if 0 < waves < 240:
            tags.append(f"WG_IMBALANCE(SQ_WAVES={int(waves)}<240->fill_60_CUs)")
        bc = float(pmc.get("SQ_LDS_BANK_CONFLICT") or 0)
        if bc > 50000:
            tags.append(f"LDS_BANK_CONFLICT({int(bc)}->pad_LDS_stride)")

    if gbs is not None and 0 < float(gbs) < (0.35 * peak_gbs):
        pct = 100.0 * float(gbs) / peak_gbs
        tags.append(
            f"STARVED_BW({float(gbs):.0f}GB/s={pct:.0f}%->run_DiffBench_Ladder:orig->no_act->wt_only->stream)"
        )
    if sol_floor_us > 0.0 and us is not None and float(us) < sol_floor_us:
        tags.append(f"SOL_PLAUSIBILITY_ALARM({float(us):.2f}us<{sol_floor_us:.2f}us->audit_cheat)")
    if gbs is not None and float(gbs) > peak_gbs * 1.05:
        tags.append(f"SOL_PLAUSIBILITY_ALARM({float(gbs):.0f}GB/s>{peak_gbs:.0f}GB/s->L2_hit_or_bug)")

    return tags if tags else ["CLEAN_STATIC"]


def format_tags(metrics: Dict[str, Any], **kwargs: Any) -> str:
    return "|".join(diagnose_bottlenecks(metrics, **kwargs))
