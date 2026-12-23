"""Deterministic MI50 (gfx906) Physics Equation Engine & Prover."""

from .equations import (
    calc_kernel_time_us,
    calc_occupancy,
    calc_step_and_tok_s,
    calc_vram_admission,
    rank_bottlenecks,
)
from .compose import compose_proposals
from .prover import prove_proposal
from .registry import (
    EXIT_SPEC_NOT_FOUND,
    EXIT_TAMPERED_SPEC,
    SpecBundle,
    SpecNotFoundError,
    TamperedSpecError,
    list_baselines,
    list_hw,
    list_models,
    load_bundle,
    load_lockfile,
    sha256_file,
)
from .schema import PROPOSAL_SCHEMA, normalize_proposal

__all__ = [
    "PROPOSAL_SCHEMA",
    "normalize_proposal",
    "EXIT_SPEC_NOT_FOUND",
    "EXIT_TAMPERED_SPEC",
    "SpecBundle",
    "SpecNotFoundError",
    "TamperedSpecError",
    "calc_kernel_time_us",
    "calc_occupancy",
    "calc_step_and_tok_s",
    "calc_vram_admission",
    "compose_proposals",
    "list_baselines",
    "list_hw",
    "list_models",
    "load_bundle",
    "load_lockfile",
    "prove_proposal",
    "rank_bottlenecks",
    "sha256_file",
]
