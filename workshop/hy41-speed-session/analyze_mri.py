#!/usr/bin/env python3
"""Verify full-scale MRI coverage, parity, thermals, and print per-operation/kernel breakdowns."""
import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


def analyze(out_dir: Path):
    mri_csv = out_dir / 'mri_raw.csv'
    eng_log = out_dir / 'engine.stdout.log'
    err_log = out_dir / 'run.stderr.log'
    res_json = out_dir / 'results.json'

    print(f'=== Analyzing {out_dir} ===')

    # 1. Check VRAM admission & peaks from engine stdout
    eng_text = eng_log.read_text(errors='replace') if eng_log.exists() else ''
    for pat in (r'^PRIVATE_MODE .*$', r'^BOUNDED_ROOM .*$', r'^ROOM .*$', r'^START .*$'):
        for m in re.finditer(pat, eng_text, re.M):
            print(' ', m.group(0))

    # 2. Check parity across waves
    if res_json.exists():
        results = json.loads(res_json.read_text())
        by_key = defaultdict(list)
        for r in results:
            by_key[(r['depth'], r['idx'])].append((r['mode'], r['count'], r['tokens']))
        parity_ok = True
        for (d, idx), entries in sorted(by_key.items()):
            ref_mode, ref_c, ref_toks = entries[0]
            for mode, c, toks in entries[1:]:
                if toks != ref_toks:
                    print(f'  PARITY FAIL depth={d} idx={idx}: {ref_mode}(c={ref_c}) len={len(ref_toks)} != {mode}(c={c}) len={len(toks)}')
                    parity_ok = False
        print(f'  Token parity across all waves/widths: {"PASS" if parity_ok else "FAIL"} ({len(results)} requests)')

    # 3. Uninstrumented steady decode step timings (PH1)
    ph1_by_width = defaultdict(list)
    ph1_rebound = defaultdict(list)
    ph1_sampled = defaultdict(list)
    for m in re.finditer(
        r'^PH1 epoch=(\d+) n=(\d+) rebound=(\d+) sampled=(\d+) total_us=([\d.]+) bind_us=([\d.]+) '
        r'lists_us=([\d.]+) check_us=([\d.]+) route_us=([\d.]+) submit_us=([\d.]+) table_us=([\d.]+) '
        r'fences=(\d+) fence_us=([\d.]+) tail_us=([\d.]+)',
        eng_text, re.M
    ):
        n = int(m.group(2))
        reb = int(m.group(3))
        samp = int(m.group(4))
        tot_ms = float(m.group(5)) / 1000.0
        lists_ms = float(m.group(7)) / 1000.0
        if reb:
            ph1_rebound[n].append((tot_ms, lists_ms))
        elif samp:
            ph1_sampled[n].append(tot_ms)
        else:
            ph1_by_width[n].append(tot_ms)

    print('\n--- Uninstrumented Steady Decode (PH1, rebound=0, sampled=0) ---')
    print(f'{"C":>3} {"Steps":>5} {"Mean ms":>9} {"Med ms":>9} {"Min ms":>9} {"Max ms":>9} {"tok/s/chat":>11} {"agg tok/s":>10} {"Rebound ms":>11} {"Sampled ms":>11}')
    for c in sorted(set(ph1_by_width) | set(ph1_rebound)):
        vals = ph1_by_width[c]
        reb_s = f'{statistics.median(x[0] for x in ph1_rebound[c]):.2f}' if ph1_rebound[c] else '-'
        smp_s = f'{statistics.median(ph1_sampled[c]):.2f}' if ph1_sampled[c] else '-'
        if vals:
            mean = statistics.mean(vals)
            med = statistics.median(vals)
            per_chat = 1000.0 / mean
            print(f'{c:3d} {len(vals):5d} {mean:9.3f} {med:9.3f} {min(vals):9.3f} {max(vals):9.3f} {per_chat:11.2f} {per_chat*c:10.2f} {reb_s:>11} {smp_s:>11}')

    # 4. Prefill intervals (PREINTERVAL) from stderr
    err_text = err_log.read_text(errors='replace') if err_log.exists() else ''
    pre_unstamped = []
    pre_stamped = []
    for m in re.finditer(
        r'PREINTERVAL batch=(\d+) parts=(\d+) stamp=(\d+) wall_us=([\d.]+) setup_us=([\d.]+) '
        r'rows_us=([\d.]+) submit_us=([\d.]+) fence_us=([\d.]+) breathe_us=([\d.]+)',
        err_text
    ):
        wall_ms = float(m.group(4)) / 1000.0
        fence_ms = float(m.group(8)) / 1000.0
        breathe_ms = float(m.group(9)) / 1000.0
        if int(m.group(3)) == 0:
            pre_unstamped.append((wall_ms, fence_ms, breathe_ms))
        else:
            pre_stamped.append((wall_ms, fence_ms, breathe_ms))
    if pre_unstamped or pre_stamped:
        print(f'\n--- Prefill Intervals (128-row batches) ---')
        if pre_unstamped:
            mw = statistics.median(x[0] for x in pre_unstamped)
            mf = statistics.median(x[1] for x in pre_unstamped)
            mb = statistics.median(x[2] for x in pre_unstamped)
            print(f'  Unstamped controls: n={len(pre_unstamped)} med_wall={mw:.2f} ms ({128000/mw:.1f} tok/s) med_fence={mf:.2f} ms med_breathe={mb:.2f} ms')
        if pre_stamped:
            mw = statistics.median(x[0] for x in pre_stamped)
            print(f'  Stamped batches:    n={len(pre_stamped)} med_wall={mw:.2f} ms')

    # Thermal peaks
    for m in re.finditer(r'peak HBM, junction, VrMem1 raw.*', err_text):
        print('  Thermal:', m.group(0))
    pauses = len(re.findall(r'^thermal pause ', err_text, re.M))
    print(f'  Thermal pauses: {pauses}')

    # 5. Full MRI CSV coverage & breakdown
    if not mri_csv.exists():
        print('  ERROR: mri_raw.csv missing!')
        return

    groups = defaultdict(list)  # (phase, mode, width, epoch, row_if_prefill) -> list of rows
    total_rows = 0
    bad_mono = 0
    with mri_csv.open() as f:
        r = csv.reader(f)
        for row in r:
            if not row or row[0] != 'MRI_RAW':
                continue
            total_rows += 1
            card = int(row[1])
            epoch = int(row[2])
            lidx = int(row[3])
            layer = int(row[4])
            kernel = row[5]
            what = row[6]
            t0 = int(row[7])
            t1 = int(row[8])
            phase = row[9]
            mode = row[10]
            width = int(row[11])
            rows_cnt = int(row[12])
            row_id = int(row[13])
            if t1 < t0:
                bad_mono += 1
            key = (phase, mode, width, epoch, row_id if phase == 'prefill' else -1)
            groups[key].append((card, lidx, layer, kernel, what, (t1 - t0) / 25.0, rows_cnt, row_id))

    print(f'\n--- Full MRI Raw Coverage ({total_rows} rows, {len(groups)} traces, bad_mono={bad_mono}) ---')
    for key in sorted(groups):
        phase, mode, width, epoch, batch = key
        items = groups[key]
        cards = sorted(set(x[0] for x in items))
        layers = sorted(set(x[2] for x in items))
        by_card = defaultdict(list)
        for x in items:
            by_card[x[0]].append(x)
        # Print summary for rank 2 (or slowest rank)
        card_totals = {c: sum(x[5] for x in lst) / 1000.0 for c, lst in by_card.items()}
        slow_c = max(card_totals, key=card_totals.get)
        n_launches = len(by_card[slow_c])
        print(f'\n  Trace phase={phase} mode={mode} width={width} epoch={epoch} batch={batch}: '
              f'cards={cards} layers={min(layers)}..{max(layers)} ({len(layers)}) launches/card={n_launches} '
              f'sum_ms={ {c: round(v, 3) for c, v in sorted(card_totals.items())} }')
        # Top 12 (kernel, what) on slowest card
        by_kw = defaultdict(lambda: [0, 0.0])
        for _, _, _, k, w, us, _, _ in by_card[slow_c]:
            by_kw[(k, w)][0] += 1
            by_kw[(k, w)][1] += us
        for (k, w), (cnt, us) in sorted(by_kw.items(), key=lambda kv: -kv[1][1])[:12]:
            print(f'    {us/1000.0:7.3f} ms ({cnt:4d}x)  {k:<32s}  {w}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir', type=Path)
    analyze(ap.parse_args().out_dir)
