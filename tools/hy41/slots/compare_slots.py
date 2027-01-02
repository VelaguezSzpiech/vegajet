#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-check a private raw batch against independent serial raw traces."""
from collections import defaultdict
import argparse
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "determinism"))
from compare import compare, parse_line, read_trace, require  # noqa: E402

NUM = r"[0-9]+\.[0-9]+"
LABEL = r"[A-Za-z0-9_-]+"
MODE = re.compile(r"PRIVATE_MODE slots=([1-4]) replicated=1 draft_loaded=1 speculation=0 serving=0")
SUMMARY = re.compile(r"PRIVATE_BATCH slots=([1-4]) context=(\d+) format=(0|2) target_only=1 prefill_serial=([01]) "
                     rf"common_steps=(\d+) first_us=({NUM}) last_us=({NUM})")
STEP = re.compile(rf"PRIVATE_STEP i=(\d+) slots=([1-4]) start_us=({NUM}) end_us=({NUM})")
RESULT = re.compile(rf"PRIVATE_RESULT case=({LABEL}) slot=(\d+) prompt=(\d+) count=(\d+) ids=(\d+(?:,\d+)*)")
PREFILL = re.compile(r"PRIVATE_PREFILL row=(\d+) tokens=(\d+) prompt_us=\d+ copied=([01])")


def read_batch(lines):
    width, header, steps, outputs = 0, None, [], {}
    parts = defaultdict(list)
    order, begins, ends, prefilled = [], [], [], []
    for line in lines:
        if 'HY41V2' in line:
            require(line.endswith('\n') and width, "truncated event or missing raw mode")
            kind, fields = parse_line(line)
            name = fields['case']
            if kind == 'BEGIN':
                require(not order and len(begins) < width, "late or excess arrival")
                begins.append(name)
            elif kind == 'ROW':
                require(not header and len(begins) == width, "unexpected completion")
                order.append(name)
            elif kind == 'END':
                require(header and len(steps) == header[4], "premature termination")
                ends.append(name)
            parts[name].append(line)
            continue
        if 'PRIVATE_' not in line:
            continue
        require(line.endswith('\n'), "truncated progress data")
        s = line.rstrip('\n')
        if m := MODE.fullmatch(s):
            require(not width, "duplicate batch")
            width = int(m[1])
        elif m := SUMMARY.fullmatch(s):
            require(not header and width == int(m[1]), "missing mode or duplicate summary")
            header = tuple(map(int, m.groups()[:5])) + tuple(map(float, m.groups()[5:]))
        elif m := STEP.fullmatch(s):
            require(header and int(m[1]) == len(steps) and int(m[2]) == width, "timeline mismatch")
            start, end = float(m[3]), float(m[4])
            require(math.isfinite(end) and end > start >= (steps[-1][1] if steps else 0), "invalid interval")
            steps.append((start, end))
        elif m := RESULT.fullmatch(s):
            name, slot, length, count, ids = m.groups()
            require(header and name not in outputs and int(slot) == len(outputs), "duplicate or wrong slot")
            outputs[name] = int(length), int(count), list(map(int, ids.split(',')))
        elif m := PREFILL.fullmatch(s):
            require(not header and not order, "unexpected prefill")
            prefilled.append(tuple(map(int, m.groups())))
        else:
            raise ValueError("unrecognized private event")

    require(width in (2, 3, 4) and header and len(outputs) == width, "need one complete multi-slot batch")
    names = list(outputs)
    _, context, fmt, prefill, count, first, last = header
    require(0 < count <= context <= 1048576 and len(steps) == count, "step coverage")
    require((fmt == 0) == (context <= 262144) and context % 128 == 0, "native precision or context")
    require(steps[0][1] == first and steps[-1][1] == last, "inconsistent time boundaries")
    require(begins == ends == names and set(parts) == set(names), "case identity mismatch")
    require(order == names * count, "slots did not progress in every target pass")
    expect = [(m, outputs[names[m]][0], int(m != 0)) for m in range(width - 1, -1, -1)] if prefill else []
    require(prefilled == expect, "missing or reordered prefill")
    traces = {}
    for name in names:
        t = read_trace(parts[name])[name]
        b = t['begin']
        length, produced, ids = outputs[name]
        require(context == b['context'] and length == b['prompt'] and b['budget'] == produced == count,
                "prompt, output or context mismatch")
        require(bool(t['reader']) == bool(prefill) == (length > 2048), "wrong reader path")
        require(b['kv'] == (8 if fmt == 0 else 5) and t['end']['reason'] == 'length', "wrong format or stop")
        require(ids == [r['id'] for r in t['rows']], "target IDs differ from delivered IDs")
        traces[name] = t
    require(len({t['begin']['input'] for t in traces.values()}) == width, "need distinct prompts")
    require(len({tuple(data[2]) for data in outputs.values()}) == width, "need distinguishable outputs")
    return traces, steps


def verify(lines, independent):
    batch, steps = read_batch(lines)
    require(len(independent) == len(batch), "need one independently recorded serial log per slot")
    refs = {}
    for stream in independent:
        control = read_trace(stream)
        require(len(control) == 1, "serial control must contain exactly one request")
        event = next(iter(control.values()))
        identity = event['begin']['input']
        require(identity not in refs, "duplicate control")
        refs[identity] = event
    for name, result in batch.items():
        b = result['begin']
        ref = refs.get(b['input'])
        require(ref and b['reset'] == ref['begin']['reset'], "missing control or unequal padding policy")
        require(bool(ref['reader']) == bool(result['reader']), "different reader paths")
        report = compare(ref, result, raw_off=True)
        require(report['diagnostic_match'], f"{name} divergent: {report}")
    return dict(slots=len(batch), common_steps=len(steps), completed_rows=len(batch) * len(steps),
                aligned_rank_bits=True, logged_interval_us=steps[-1][1] - steps[0][0],
                diagnostic_timing=True, device_certification=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('serial', nargs='+', type=Path)
    opts = parser.parse_args()
    try:
        paths = [opts.batch, *opts.serial]
        require(len({(p.stat().st_dev, p.stat().st_ino) for p in paths}) == len(paths), "aliased log")
        with opts.batch.open() as stream:
            print(json.dumps(verify(stream, (p.read_text().splitlines(True) for p in opts.serial))))
    except (ValueError, OSError) as exc:
        sys.exit(f"invalid independent run: {exc}")
