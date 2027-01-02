#!/usr/bin/env python3
"""Refit IQ1_S expert placement on six clmri/qual6 domains + new chat dialogues.
All 15,360 experts stay in the placement (resident=1 on card, 0=cold in RAM).
Builds two 31.5 GiB/card placements: no draft reserve, and 2.4 GiB/card draft reserve.
Judges on held-out token halves per domain (first half fit, second half test), and
reports the 36-slot cache hit rate with the clmri RAM-expert timing model.
"""
import argparse, collections, hashlib, json, sys
from pathlib import Path

ROOT = Path('/srv/dev/projects/ds41-iq1m')
sys.path.insert(0, str(ROOT / 'main/src/tools'))
sys.path.insert(0, str(ROOT / 'clmri/work/real'))
from ram_replay import sizes
import sim

SZ = sim.SZ
KEYS = sim.KEYS
GBPS = sim.GBPS
HOT_US = sim.HOT_US
COLD_US = sim.COLD_US
ALL = [(l, e) for l in range(40) for e in range(384)]
QUAL = ROOT / 'dsdense/work/qual6'
SIX = ['code', 'maths', 'prose', 'thinking', 'german', 'tool-calls']
CHAT_JOBS = {
    'outA': {
        'code': 'en_kitchen_chat', 'maths': 'en_travel_thinking',
        'prose': 'en_moving_chat', 'thinking': 'de_backen_chat',
        'german': 'de_wohnung_chat',
    },
    'outB': {
        'code': 'en_email_thinking', 'maths': 'en_weekend_chat',
        'prose': 'de_termine_thinking', 'thinking': 'de_reise_thinking',
        'german': 'de_werkstatt_chat',
    },
}


def load_trace_rows(path):
    rows = {}
    with open(path) as f:
        for line in f:
            a = list(map(int, line.split()))
            assert len(a) == 8, (path, len(a))
            assert len(set(a[2:])) == 6 and all(0 <= e < 384 for e in a[2:])
            rows[(a[0], a[1])] = a[2:]
    return rows


def load_qual_domains():
    out = {}
    for d in SIX:
        p = QUAL / 'place' / d / 'trace'
        if p.exists():
            rows = load_trace_rows(p)
            n = max(p for p, _ in rows) + 1
        else:
            comb = QUAL / 'comb'
            seg = {x[0]: (int(x[1]), int(x[2])) for x in
                   (l.split() for l in (comb / 'segments').read_text().splitlines())}
            first, n = seg[d]
            allrows = load_trace_rows(comb / 'all.trace')
            rows = {(p - first, l): v for (p, l), v in allrows.items()
                    if first <= p < first + n}
        toks = [[rows[(p, l)] for l in range(40)] for p in range(n)]
        out[d] = toks
    return out


def load_chat_dialogues(capdir):
    """Returns list of dicts name, lang, thinking, tokens (list of tokens[routes]).
    Supports either the fixed qual6 layout (outA/outB with code..german names) or a
    generic survey output whose segments are named '<arm>@<dialogue>' or '<dialogue>'."""
    meta = {d['name']: d for d in json.loads(
        (ROOT / 'dsmoe/work/chat_corpus/corpus.json').read_text())['dialogues']}
    outs = []
    if (capdir / 'segments').exists() and (capdir / 'all.trace').exists():
        outs.append(capdir)
    else:
        for child in sorted(capdir.iterdir()):
            if child.is_dir() and (child / 'segments').exists() and (child / 'all.trace').exists():
                outs.append(child)
    found = {}
    for od in outs:
        seg = [l.split() for l in (od / 'segments').read_text().splitlines()]
        segd = {x[0]: (int(x[1]), int(x[2])) for x in seg}
        rows = load_trace_rows(od / 'all.trace')
        mapping = CHAT_JOBS.get(od.name, {})
        for toolname, (first, n) in segd.items():
            chatname = None
            if '@' in toolname:
                cand = toolname.rsplit('@', 1)[1]
                if cand in meta:
                    chatname = cand
            elif toolname in mapping:
                chatname = mapping[toolname]
            elif toolname in meta:
                chatname = toolname
            if chatname is None or chatname in found:
                continue
            if n != meta[chatname]['tokens']:
                raise SystemExit(f'capture {od.name}:{toolname} has {n} tokens, expected {meta[chatname]["tokens"]}')
            toks = []
            for p in range(n):
                tok = [rows[(first + p, l)] for l in range(40)]
                toks.append(tok)
            found[chatname] = dict(name=chatname, lang=meta[chatname]['lang'],
                                   thinking=meta[chatname]['thinking'], tokens=toks)
    if len(found) != 10:
        missing = sorted(set(meta) - set(found))
        raise SystemExit(f'chat capture incomplete: found {len(found)}/10 dialogues; missing {missing}')
    return [found[k] for k in sorted(found)]


def counts(tokens):
    c = collections.Counter()
    for tok in tokens:
        for l, ids in enumerate(tok):
            for e in ids:
                c[l, e] += 1
    return c


def build(counts_all, cap):
    hot = set()
    room = cap
    for k in sorted(ALL, key=lambda k: (-counts_all[k], k)):
        if SZ[k[0]] <= room:
            hot.add(k)
            room -= SZ[k[0]]
    return hot


def save_place(hot, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for l, e in ALL:
            f.write(f'{l} {e} {SZ[l]} {int((l, e) in hot)}\n')
    return path


def place_hot(path):
    return {(int(a), int(b)) for a, b, _, h in (x.split() for x in open(path)) if h == '1'}


def hbytes(hot):
    return sum(SZ[l] for l, _ in hot)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def score_outside(hot, tokens_by_name):
    per = {}
    tp = tm = 0
    for name, tokens in tokens_by_name.items():
        p = m = 0
        for tok in tokens:
            for l, ids in enumerate(tok):
                for e in ids:
                    p += 1
                    if (l, e) not in hot:
                        m += 1
        per[name] = dict(picks=p, misses=m, outside=m / p if p else 0.0)
        tp += p
        tm += m
    return dict(picks=tp, misses=tm, outside=tm / tp if tp else 0.0, domains=per)


def run_stream(tokens, hot, slots=36, m=1, reset=False):
    """Copied clmri/work/real/sim.run with raw counters returned; optional LRU reset per chunk."""
    def one(ts):
        lru = collections.OrderedDict()
        steps = cold = hit = picks = byt = layers_cold = 0
        fetch_only = 0.0
        wait = []
        for s in range(0, len(ts) - m + 1, m):
            w = 0.0
            for l in range(40):
                need = {e for t in range(s, s + m) for e in ts[s + t - s][l]}
                off = [e for e in need if (l, e) not in hot]
                picks += len(need)
                miss = []
                for e in off:
                    if (l, e) in lru:
                        hit += 1
                        lru.move_to_end((l, e))
                    else:
                        miss.append(e)
                for e in miss:
                    if slots:
                        lru[(l, e)] = 1
                        while len(lru) > slots:
                            lru.popitem(last=False)
                k = len(miss)
                if k:
                    layers_cold += 1
                    by = [sum(SZ[l] * ((4, 2, 3) if not e & 1 else (3, 2, 4))[r] / 9
                              for e in miss) for r in range(3)]
                    f = max(by[r] / (GBPS[r] * 1e3) for r in range(3)) + 5.0
                    fetch_only += f
                    w += max(0.0, f - HOT_US[m]) + COLD_US[m]
                cold += k
                byt += k * SZ[l]
            wait.append(w)
            steps += 1
        return dict(steps=steps, cold=cold, hit=hit, picks=picks, byt=byt,
                    layers=layers_cold, fetch=fetch_only, wait=sum(wait), waits=wait)
    if reset:
        parts = [one(c) for c in tokens]
    else:
        parts = [one(tokens)]
    agg = dict(steps=0, cold=0, hit=0, picks=0, byt=0, layers=0, fetch=0.0, wait=0.0, waits=[])
    for r in parts:
        for k in ('steps', 'cold', 'hit', 'picks', 'byt', 'layers'):
            agg[k] += r[k]
        agg['fetch'] += r['fetch']
        agg['wait'] += r['wait']
        agg['waits'] += r['waits']
    n = max(1, agg['steps'])
    ws = sorted(agg['waits'])
    return dict(cold=agg['cold'] / n, mb=agg['byt'] / n / 1e6,
                layers=agg['layers'] / n, fetch_us=agg['fetch'] / n,
                wait_us=agg['wait'] / n,
                p50=ws[len(ws) // 2] if ws else 0.0,
                p90=ws[int(len(ws) * 0.9)] if ws else 0.0,
                cache_hit=agg['hit'] / max(1, agg['hit'] + agg['cold']),
                outside=agg['cold'] / max(1, agg['picks']),
                steps=n, cold_raw=agg['cold'], hit_raw=agg['hit'],
                picks_raw=agg['picks'], mb_raw=agg['byt'] / 1e6)


def eval_placement(hot, test_map, chunks_map, slots=36):
    out = score_outside(hot, test_map)
    per = {}
    all_metrics = {1: dict(steps=0, cold=0, hit=0, picks=0, byt=0, wait=0.0),
                   6: dict(steps=0, cold=0, hit=0, picks=0, byt=0, wait=0.0)}
    # slot cache metrics: for six domains one test stream; chat resets per dialogue
    cache_metric = {}
    for name, chunks in chunks_map.items():
        r1 = run_stream(chunks, hot, slots, 1, reset=(name == 'chat' and len(chunks) > 1))
        r6 = run_stream(chunks, hot, slots, 6, reset=(name == 'chat' and len(chunks) > 1))
        cache_metric[name] = dict(
            m1=dict(cold=r1['cold'], mb=r1['mb'], wait_us=r1['wait_us'],
                    p50=r1['p50'], p90=r1['p90'], cache_hit=r1['cache_hit']),
            m6=dict(cold=r6['cold'], mb=r6['mb'], wait_us=r6['wait_us'],
                    p50=r6['p50'], p90=r6['p90'], cache_hit=r6['cache_hit']))
        for m, r in ((1, r1), (6, r6)):
            a = all_metrics[m]
            a['steps'] += r['steps']
            a['cold'] += r['cold_raw']
            a['hit'] += r['hit_raw']
            a['picks'] += r['picks_raw']
            a['byt'] += r['mb_raw']
            a['wait'] += r['wait_us'] * r['steps']
    summary = {}
    for m, a in all_metrics.items():
        n = max(1, a['steps'])
        summary[m] = dict(cold=a['cold'] / n, mb=a['byt'] / n,
                          wait_us=a['wait'] / n,
                          cache_hit=a['hit'] / max(1, a['hit'] + a['cold']),
                          steps=n)
    return dict(outside=out, cache=cache_metric, summary=summary)


def fmt_domain_table(res, domains):
    lines = []
    lines.append('| domain | tokens | outside % | cold/tok | MB/tok | wait us/tok | cache hit % | cold/6row | wait us/6row | hit % 6row |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for d in domains:
        o = res['outside']['domains'][d]
        c1 = res['cache'][d]['m1']
        c6 = res['cache'][d]['m6']
        lines.append(f"| {d} | {o['picks']//240} | {100*o['outside']:.2f} | {c1['cold']:.2f} | {c1['mb']:.2f} | "
                     f"{c1['wait_us']:.0f} | {100*c1['cache_hit']:.1f} | {c6['cold']:.2f} | {c6['wait_us']:.0f} | "
                     f"{100*c6['cache_hit']:.1f} |")
    s1 = res['summary'][1]; s6 = res['summary'][6]
    lines.append(f"| **ALL** | {res['outside']['picks']//240} | {100*res['outside']['outside']:.2f} | "
                 f"{s1['cold']:.2f} | {s1['mb']:.2f} | {s1['wait_us']:.0f} | {100*s1['cache_hit']:.1f} | "
                 f"{s6['cold']:.2f} | {s6['wait_us']:.0f} | {100*s6['cache_hit']:.1f} |")
    return '\n'.join(lines)


def engine_dry(path, shard, modules, t1_input, engine_bin):
    """Run the clmri prefill engine --dry on a 31.5 GiB placement; returns (rc, line)."""
    cmd = [str(engine_bin), '--no-fallback', '--dry', str(shard), str(path),
           str(modules), str(t1_input), '16']
    env = dict(__import__('os').environ)
    env['VJ_IQ_CARD_LIMIT_GIB'] = '31.5'
    env['VJ_IQ_VERIFY_FLOW'] = '1'
    r = __import__('subprocess').run(cmd, capture_output=True, text=True, env=env, timeout=180)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
    summary = next((l for l in reversed(lines) if l.startswith('DERIVED rows=')), lines[-1] if lines else '')
    return r.returncode, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capdir', default=str(ROOT / 'dsmoe/work/chat_capture'))
    ap.add_argument('--outdir', default=str(ROOT / 'dsmoe/work/chat_place'))
    ap.add_argument('--slots', type=int, default=36)
    ap.add_argument('--shard', default='/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf')
    ap.add_argument('--modules', default=str(ROOT / 'main/work/step/ov_26c75802/mod'))
    ap.add_argument('--t1-input', default=str(ROOT / 'main/work/t26/in26/fit-code.in'))
    ap.add_argument('--engine-bin', default=str(ROOT / 'clmri/work/step/g2/iq'))
    args = ap.parse_args()
    capdir = Path(args.capdir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    six = load_qual_domains()
    dialogs = load_chat_dialogues(capdir)
    chat_all = [tok for d in dialogs for tok in d['tokens']]
    domains = SIX + ['chat']
    all_map = dict(six)
    all_map['chat'] = chat_all
    print('tokens per domain:', {d: len(all_map[d]) for d in domains}, 'total', sum(len(v) for v in all_map.values()))

    cap_base = hbytes(place_hot(ROOT / 'iq1s/work/place/S315.place'))
    reserve_per_card = 2_400_000_000
    reserve_gib_each = 2.4 * (1 << 30)
    print('cap_base 31.5 GiB total expert bytes', cap_base, 'GiB', cap_base / (1 << 30))
    cap_nodraft = cap_base
    cap_draft = int(cap_base - 3 * reserve_gib_each)

    all_counts = collections.Counter()
    for d in domains:
        all_counts.update(counts(all_map[d]))
    hot_nodraft = build(all_counts, cap_nodraft)
    hot_draft = build(all_counts, cap_draft)
    p_nd = save_place(hot_nodraft, outdir / 'S315_chat7.place')
    p_dr = save_place(hot_draft, outdir / 'S315_draft_chat7.place')
    print('final placements:', p_nd, len(hot_nodraft), hbytes(hot_nodraft),
          '|', p_dr, len(hot_draft), hbytes(hot_draft))

    # Held-out halves: fit first half of every domain (each chat dialogue split at half), test rest.
    fit_counts = collections.Counter()
    test_map = {}
    chunks_map = {}
    for d in SIX:
        toks = all_map[d]
        cut = len(toks) // 2
        fit_counts.update(counts(toks[:cut]))
        test_map[d] = toks[cut:]
        chunks_map[d] = [tok for tok in toks[cut:]]
    # chat: each dialogue split first/second half to keep languages/modes balanced
    chat_test_chunks = []
    chat_test_all = []
    for d in dialogs:
        toks = d['tokens']
        cut = len(toks) // 2
        fit_counts.update(counts(toks[:cut]))
        chat_test_chunks.append(toks[cut:])
        chat_test_all.extend(toks[cut:])
    test_map['chat'] = chat_test_all
    chunks_map['chat'] = chat_test_chunks
    print('held-out test tokens:', {d: len(test_map[d]) for d in domains},
          'total', sum(len(v) for v in test_map.values()))

    hot_fit_nd = build(fit_counts, cap_nodraft)
    hot_fit_dr = build(fit_counts, cap_draft)
    p_fit_nd = save_place(hot_fit_nd, outdir / 'S315_chat7_fitfirst.place')
    p_fit_dr = save_place(hot_fit_dr, outdir / 'S315_draft_chat7_fitfirst.place')
    print('half-fit placements:', p_fit_nd, len(hot_fit_nd), '|', p_fit_dr, len(hot_fit_dr))

    ref_nd = place_hot(ROOT / 'iq1s/work/place/S315.place')
    ref_dr_gib = place_hot(QUAL / 'place/S315_draft240GiB.place')
    ref_dr_qual = place_hot(QUAL / 'place/S315_draft.place')

    results = {}
    for label, hot in [('S315_baseline', ref_nd),
                       ('S315_chat7_half_fit', hot_fit_nd),
                       ('S315_chat7_final', hot_nodraft),
                       ('S315_draft240GiB_baseline', ref_dr_gib),
                       ('S315_chat7_draft_half_fit', hot_fit_dr),
                       ('S315_chat7_draft_final', hot_draft)]:
        print('scoring', label, 'resident', len(hot), 'bytes', hbytes(hot))
        results[label] = eval_placement(hot, test_map, chunks_map, args.slots)

    metrics = {}
    for label, path in [('S315_baseline', ROOT / 'iq1s/work/place/S315.place'),
                        ('S315_draft240GiB_baseline', QUAL / 'place/S315_draft240GiB.place'),
                        ('S315_chat7_half_fit', p_fit_nd),
                        ('S315_chat7_draft_half_fit', p_fit_dr),
                        ('S315_chat7_final', p_nd),
                        ('S315_chat7_draft_final', p_dr)]:
        h = place_hot(path)
        metrics[label] = dict(path=str(path), resident=len(h),
                              bytes=hbytes(h), sha256=sha256(path),
                              cap=cap_draft if 'draft' in label else cap_nodraft,
                              all_experts_present=len(h) > 0 and path.stat() and
                              (sum(1 for _ in open(path)) == 15360))
    dry = {}
    for label, path in [('S315_chat7_final', p_nd), ('S315_chat7_draft_final', p_dr)]:
        rc, summ = engine_dry(path, args.shard, args.modules, args.t1_input, args.engine_bin)
        dry[label] = dict(rc=rc, summary=summ, engine=str(args.engine_bin),
                          card_limit_gib=31.5)
        metrics[label]['engine_dry_rc'] = rc
        print('engine --dry', label, 'rc', rc, '|', summ[:200])
    report = dict(
        engine_dry=dry,
        note='All 15,360 experts kept; cold experts stay in RAM. Held-out = fit first halves '
             'of all seven domains, test second halves; final placements fit all captured routes. '
             'Cache metrics from clmri/work/real/sim.py model, 36 slots; chat LRU reset per dialogue.',
        tokens={d: len(all_map[d]) for d in domains},
        test_tokens={d: len(test_map[d]) for d in domains},
        cap_nodraft=cap_nodraft, cap_draft=cap_draft,
        reserve_per_card_gib=2.4, reserve_total_bytes=int(3 * reserve_gib_each),
        placements=metrics, results=results)
    (outdir / 'report.json').write_text(json.dumps(report, indent=2))

    # Markdown report
    md = []
    md.append('# IQ1_S placement refit: six clmri domains + new chat\n')
    md.append(f'Captured tokens: ' + ', '.join(f'{d} {len(all_map[d])}' for d in domains) +
              f' (total {sum(len(v) for v in all_map.values())}). ')
    md.append('All 15,360 experts are present in every placement; cold experts stay in RAM. '
              'Placement capacity is the expert bytes of the existing 31.5 GiB/card S315.place: '
              f'{cap_base} B ({cap_base/(1<<30):.2f} GiB across three cards). '
              'Draft-reserved capacity subtracts 2.4 GiB on each of three cards '
              f'(3 x {int(reserve_gib_each)} B = {int(3*reserve_gib_each)} B).\n')
    md.append('## Final placement files\n')
    md.append('| placement | resident experts | resident GiB | bytes | SHA256 |')
    md.append('|---|---:|---:|---:|---|')
    for label in ('S315_chat7_final', 'S315_chat7_draft_final'):
        m = metrics[label]
        md.append(f"| `{Path(m['path']).name}` | {m['resident']} | {m['bytes']/(1<<30):.2f} | "
                  f"{m['bytes']} | `{m['sha256']}` |")
    md.append('\nEngine dry check (clmri prefill engine, `VJ_IQ_CARD_LIMIT_GIB=31.5`):\n')
    for label in ('S315_chat7_final', 'S315_chat7_draft_final'):
        d = dry[label]
        md.append(f"- `{Path(metrics[label]['path']).name}`: rc={d['rc']} {(d['summary'] or '').replace('|','/')}")
    md.append('\nHalf-fit placement files used for held-out scoring are also saved in the same folder.\n')
    md.append('## Held-out halves (fit first half of every domain, test second half)\n')
    md.append('Timing columns use the clmri `sim.py` DERIVED model (host RAM 14/7/14 GB/s, '
              'hot 80 us m=1 / 315 us m=6, cold launch 25/40 us, 4/2/3 split). '
              '`cache hit` is the fraction of off-card expert picks served by the 36-slot cache.\n')
    for label, title in [
        ('S315_chat7_half_fit', 'Refit no draft reserve (half-fit)'),
        ('S315_baseline', 'Existing S315 baseline'),
        ('S315_chat7_draft_half_fit', 'Refit with 2.4 GiB/card draft reserve (half-fit)'),
        ('S315_draft240GiB_baseline', 'Existing S315_draft240GiB baseline')]:
        md.append(f'### {title}\n')
        md.append(fmt_domain_table(results[label], domains))
        md.append('')
    md.append('## Final full-fit placements (evaluated on the same held-out halves, in-sample)\n')
    for label, title in [('S315_chat7_final', 'Final S315_chat7.place'),
                         ('S315_chat7_draft_final', 'Final S315_draft_chat7.place')]:
        md.append(f'### {title}\n')
        md.append(fmt_domain_table(results[label], domains))
        md.append('')
    (outdir / 'report.md').write_text('\n'.join(md))
    print('wrote', outdir / 'report.md', outdir / 'report.json')
    # compact console summary
    for label in ('S315_baseline', 'S315_chat7_half_fit',
                  'S315_draft240GiB_baseline', 'S315_chat7_draft_half_fit'):
        r = results[label]
        s1 = r['summary'][1]; s6 = r['summary'][6]
        print(f"{label:32s} outside {100*r['outside']['outside']:.2f}%  "
              f"cold/tok {s1['cold']:.2f} wait {s1['wait_us']:.0f}us hit {100*s1['cache_hit']:.1f}%  "
              f"6row cold {s6['cold']:.2f} wait {s6['wait_us']:.0f}us")
        for d in domains:
            o = r['outside']['domains'][d]
            c1 = r['cache'][d]['m1']
            print(f"  {d:11s} outside {100*o['outside']:5.2f}%  cold/tok {c1['cold']:.2f}  wait {c1['wait_us']:.0f}us  hit {100*c1['cache_hit']:.1f}%")


if __name__ == '__main__':
    main()
