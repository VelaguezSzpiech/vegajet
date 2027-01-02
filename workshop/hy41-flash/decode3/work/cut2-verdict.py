#!/usr/bin/env python3
"""cut2-verdict.py LOG [CLIMB91]
Fixed pass/fail rule for decode3 cut2 (teacher-forced top-k expert routing sweep).
Checks, in order:
 1. VALID: exact arm (entry 0) prompt sizes and first 48 generated tokens equal climb91 on en, code, de and tool.
 2. SANITY: @cutx16 gives 0 best logits different from exact on every case, KL 0/100%, and the same continuation tokens.
 3. QUALITY: each candidate arm mean KL <= 0.01 on every KL case, overall top-1 >= 98% (>=95% per text),
    and copyedit/tool continuation tokens identical to exact.
 4. SPEED: each accepted candidate median NEW token-to-token time at least 100 us/step below exact on
    the majority of GEN cases (report per case and median).
"""
import re, sys

GOLDEN_CASES = ['en', 'code', 'de', 'tool']
KL_CASES = ['klen', 'klcode', 'klde', 'kltool', 'klcopy']
GEN_CASES = ['en', 'code', 'de', 'tool', 'copyedit']

def parse(path):
    arms, cases, kl, new_us, bits, exact_lines = {}, {}, [], {}, {}, []
    entry = None
    for line in open(path, errors='replace'):
        m = re.match(r'entry (\d+): arm (\S+)', line)
        if m:
            entry = int(m.group(1)); arms[entry] = m.group(2); continue
        m = re.match(r'case (\w+): (\d+) tokens in, out:\s*(.*)$', line)
        if m and entry is not None:
            name = m.group(1); toks = [int(x) for x in m.group(3).split()]
            cases.setdefault((entry, name), (int(m.group(2)), toks)); continue
        m = re.match(r'KL entry (\d+) arm \S+ case (\w+): (\d+) positions, mean ([0-9.]+), median ([0-9.]+), p95 ([0-9.]+), max ([0-9.]+), top1 (\d+)/(\d+) \(([0-9.]+)%\), nll_next ([0-9.]+)', line)
        if m:
            kl.append({'entry': int(m.group(1)), 'case': m.group(2), 'n': int(m.group(3)), 'mean': float(m.group(4)),
                       'median': float(m.group(5)), 'p95': float(m.group(6)), 'max': float(m.group(7)),
                       'agree': int(m.group(8)), 'total': int(m.group(9)), 'pct': float(m.group(10))}); continue
        m = re.match(r'MEASURED entry (\d+) \S+ case (\w+), NEW tokens: \d+ steps, median [0-9.]+ us .* token to token ([0-9.]+) us', line)
        if m:
            new_us[(int(m.group(1)), m.group(2))] = float(m.group(3)); continue
        m = re.match(r'BITS entry (\d+) case (\w+): \d+ best logits, hash ([0-9a-f]+)', line)
        if m:
            bits[(int(m.group(1)), m.group(2))] = m.group(3); continue
        if line.startswith('EXACT case '):
            exact_lines.append(line.strip())
    return arms, cases, kl, new_us, bits, exact_lines

def main():
    if len(sys.argv) < 2:
        raise SystemExit('usage: cut2-verdict.py LOG [CLIMB91]')
    log = sys.argv[1]
    climb = sys.argv[2] if len(sys.argv) > 2 else '/srv/dev/projects/hy41-flash/draft2/work/cards/climb91.log'
    _, gcases, _, _, _, _ = parse(climb)
    arms, cases, kl, new_us, bits, exact_lines = parse(log)
    fails, warns = [], []
    if not arms:
        print('INVALID: no arms in log'); return 2
    exact = 0
    # 1. exact arm must reproduce release climb91
    golden_ok = True
    for name in GOLDEN_CASES:
        g = gcases.get((0, name))
        x = cases.get((exact, name))
        if not g or not x:
            fails.append(f'INVALID: missing case {name} in exact or climb91'); golden_ok = False; continue
        gtok, xk = g[1][:48], x[1][:48]
        if len(gtok) < 48 or len(xk) < 48:
            fails.append(f'INVALID: {name}: fewer than 48 tokens (climb91 {len(g[1])}, exact {len(x[1])})'); golden_ok = False; continue
        if g[0] != x[0]:
            fails.append(f'INVALID: {name}: prompt tokens {x[0]} != climb91 {g[0]}'); golden_ok = False
        if gtok != xk:
            first = next(i for i in range(48) if gtok[i] != xk[i])
            fails.append(f'INVALID: {name}: exact first 48 tokens differ from climb91 at {first}: {gtok[first]} != {xk[first]}'); golden_ok = False
        else:
            print(f'GOLDEN {name}: exact first 48 tokens == climb91 (prompt {x[0]}) PASS')
    if golden_ok:
        print('VALID: exact arm matches release climb91 on en, code, de, tool')
    # 2. sanity @cutx16 (entry 1)
    cutx16 = 1
    if len(arms) < 2:
        fails.append('INVALID: missing @cutx16 entry 1')
    else:
        for name in KL_CASES:
            k = next((q for q in kl if q['entry'] == cutx16 and q['case'] == name), None)
            if not k or k['total'] == 0:
                fails.append(f'SANITY: missing KL for @cutx16 case {name}'); continue
            if not (k['max'] == 0.0 and k['mean'] == 0.0 and k['agree'] == k['total']):
                fails.append(f"SANITY: @cutx16 {name}: KL mean {k['mean']:.6f} max {k['max']:.6f} top1 {k['agree']}/{k['total']}")
        for name in GEN_CASES:
            a, b = cases.get((exact, name)), cases.get((cutx16, name))
            if not a or not b or a[1] != b[1]:
                fails.append(f'SANITY: @cutx16 continuation differs from exact on {name}')
            if bits.get((exact, name)) and bits.get((exact, name)) != bits.get((cutx16, name)):
                fails.append(f'SANITY: @cutx16 BITS hash differs from exact on {name}')
        if not any('best logits differ' in l and ' 0 of ' in l for l in exact_lines):
            warns.append('SANITY: no "0 of N best logits differ" line from engine in log')
        else:
            for l in exact_lines:
                if ' 0 of ' not in l:
                    fails.append('SANITY: engine reported differing best logits: ' + l[:120])
        if not any(f.startswith('SANITY') for f in fails):
            print('SANITY @cutx16: bit-exact vs exact PASS')
    # 3/4. candidate arms entry >= 2
    accepted = []
    for e in sorted(k for k in arms if k >= 2):
        arm = arms[e]
        qok = True
        kl_e = [q for q in kl if q['entry'] == e]
        if len(kl_e) != len(KL_CASES):
            fails.append(f'QUALITY {arm}: missing KL cases ({len(kl_e)}/{len(KL_CASES)})'); qok = False
        tot = sum(q['total'] for q in kl_e); agr = sum(q['agree'] for q in kl_e)
        for q in kl_e:
            if q['mean'] > 0.01 or q['mean'] > 0.03:
                fails.append(f"QUALITY {arm} {q['case']}: mean KL {q['mean']:.6f} > 0.01"); qok = False
            if q['total'] and 100.0 * q['agree'] / q['total'] < 95.0:
                fails.append(f"QUALITY {arm} {q['case']}: top1 {100.0*q['agree']/q['total']:.1f}% < 95%"); qok = False
        if tot and 100.0 * agr / tot < 98.0:
            fails.append(f'QUALITY {arm}: overall top1 {100.0*agr/tot:.2f}% < 98%'); qok = False
        for name in ('copyedit', 'tool'):
            a, b = cases.get((exact, name)), cases.get((e, name))
            if not a or not b or a[1] != b[1]:
                fails.append(f'QUALITY {arm}: continuation differs from exact on {name}'); qok = False
        gains = []
        for name in GEN_CASES:
            x = new_us.get((exact, name)); y = new_us.get((e, name))
            if x and y: gains.append((name, x - y))
        med_gain = sorted(g for _, g in gains)[len(gains)//2] if gains else 0.0
        sp_ok = med_gain >= 100.0 and sum(1 for _, g in gains if g >= 100.0) >= 3
        print(f"ARM entry {e} {arm.split('@')[-1] if '@cut' in arm else arm}: quality {'PASS' if qok else 'FAIL'}, NEW gain median {med_gain:.1f} us/step, speed {'PASS' if sp_ok else 'FAIL'}")
        if qok and sp_ok: accepted.append(arm)
    if fails:
        print('\nFAIL: ' + '\nFAIL: '.join(fails)); return 1
    if warns: print('\nWARN: ' + '\nWARN: '.join(warns))
    print('\nPASS: exact valid; sanity exact; accepted arms: ' + (', '.join(a.split('@')[-4:] if '@' in a else a for a in accepted) if accepted else 'NONE'))
    return 0

if __name__ == '__main__':
    sys.exit(main())
