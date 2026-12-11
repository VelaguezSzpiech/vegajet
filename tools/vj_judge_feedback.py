"""Structured local judge evidence and bounded retry-card rendering."""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re
import tempfile


SCHEMA_VERSION = 1
OP_METRICS = {'median_us', 'hbm_gbps', 'eff_pct', 'mlp', 'mlp_pct', 'mlp_eff_pct', 'vgprs', 'text_bytes'}

META = re.compile(r'^hsaco gate (PASS|FAIL): (.+) \| (\d+) kernels, (\d+) waived, max vgpr_count=(\d+), '
                  r'max sgpr_spills=(\d+), max code=(\d+) B, (\d+) B spill$', re.MULTILINE)
ISA = re.compile(r'^(.+): (OK|FAIL) kernels=(\d+) instructions=(\d+) text=(\d+) B lds_dword=(\d+)'
                 r'\n((?:  [^\n]*\n)*)', re.MULTILINE)


def isa_evidence(metadata, errors, instructions):
    objects = {}
    for status, path, *values in META.findall(metadata):
        row = dict(zip(('kernels', 'waived', 'vgprs', 'sgpr_spills', 'text_bytes', 'private_spill_bytes'),
                       map(int, values)))
        objects[Path(path).name] = {**row, 'metadata_ok': status == 'PASS', 'findings': []}
    for path, status, kernels, count, text, lds, findings in ISA.findall(instructions):
        row = objects.setdefault(Path(path).name, {'findings': []})
        row.update(isa_ok=status == 'OK', scanned_kernels=int(kernels), instructions=int(count),
                   section_text_bytes=int(text), lds_dword_loads=int(lds))
        row['findings'].extend(line.strip() for line in findings.splitlines())
    for message, path in re.findall(r'^(FATAL: hsaco gate: .*?) \[(.+)\]$', errors, re.MULTILINE):
        row = objects.setdefault(Path(path).name, {'findings': []})
        row['findings'].append(message)
        spill = re.search(r'private_segment(?:_fixed_size)?=(\d+)', message)
        if spill:
            row['private_spill_bytes'] = max(row.get('private_spill_bytes', 0), int(spill[1]))
    return objects


def differences(base, candidate):
    """Only compare measurements present and finite on both arms; never impute data."""
    return {key: candidate[key] - base[key] for key in base.keys() & candidate.keys()
            if all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                   for value in (base[key], candidate[key]))}


def operator_differences(base, candidate):
    return differences({key: base[key] for key in OP_METRICS & base.keys()}, candidate)


def attach_operator_delta(entry, base):
    candidate = entry['candidate']
    entry.update(baseline=base, delta=operator_differences(base, candidate), shape_deltas=[])

    def groups(summary):
        result = defaultdict(list)
        for row in summary.get('shapes') or []:
            if isinstance(row, dict):
                shape = {key: value for key, value in row.items() if key not in OP_METRICS and key != 'digest'}
                result[json.dumps(shape, sort_keys=True)].append(row)
        return result

    old, new = groups(base), groups(candidate)
    for key in sorted(old.keys() & new.keys()):
        if len(old[key]) != 1 or len(new[key]) != 1:
            continue  # Do not align multiple indistinguishable records by accident.
        first, second = old[key][0], new[key][0]
        result = dict(shape=json.loads(key), delta=operator_differences(first, second))
        if isinstance(first.get('digest'), str) and isinstance(second.get('digest'), str):
            result['digest_equal'] = first['digest'] == second['digest']
        entry['shape_deltas'].append(result)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(value, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=True) + '\n'
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write(body)
            out.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def retry_card(card, evidence):
    if not evidence:
        return card
    document = json.dumps(evidence, indent=2, sort_keys=True, ensure_ascii=True)
    limit = 12000
    if len(document) > limit:
        summary = {key: evidence[key] for key in ('status', 'reason', 'failed_stage', 'run_id') if key in evidence}
        gates = evidence.get('evidence', {})
        ordered = {key: gates[key] for key in ('rig', 'tier2', 'tier1', 'tier0', 'review') if key in gates}
        reduced = json.dumps(dict(summary, evidence=ordered or gates), indent=2, ensure_ascii=True)
        document = reduced if len(reduced) <= limit else reduced[:limit] + '\n[truncated; see the run artifact]'
    # Indentation keeps diagnostic strings from introducing Markdown instructions.
    return card + '\n\n## Previous attempt: judge evidence\n\n' + '\n'.join('    ' + line for line in document.splitlines()) + '\n'
