#!/usr/bin/env python3
"""Independent offline verification of swarm4 analyze.py, integrity.py, quality.py, live.plan.

Strictly offline: VJ_ALLOW_GPU=0, CPU only, no writes outside s4decision/.
Never executes locked score.py. Never writes into swarm4/.
"""
import ast
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

BASE = Path('/srv/dev-bulk/builds/m5n/fast/agents/s4decision')
S4 = Path('/srv/dev-bulk/builds/m5n/fast/swarm4')
REL = Path('/srv/dev-bulk/builds/m5n/release/work')
SBX_ROOT = BASE / 'tmp' / 'sbx'

sys.path.insert(0, '/srv/dev/projects/m5n-fast/tools/m5n')
from nano import Tekken, TOKENIZER  # noqa: E402

TOK = Tekken(TOKENIZER)
EOS = TOK.eos
THINK = TOK.special['[THINK]']
END_THINK = TOK.special['[/THINK]']

EXPECTED_SHA = {
    'analyze.py': '47eb185221ab99119aed408a24c39dd378ead77b1a5b9baa9ed2a2c7aabe4e97',
    'integrity.py': '4e93fec36845b442c9fd2cb6b254048956a05c44923eae4b72ce8329ea5973b1',
    'quality.py': '09c901662c03c0decfe8c33752de376caf99fc007a48b4f50cef82d26dd323b0',
    'live.plan': 'e700d92dd99819fb5a080ba11d69ef80350d5413343543cefea1ac0590ed44df',
    'score.py': 'd992e467288c4fdeca8e6bb308f13c3067ed02dff717113a8c069b37596524b8',
    'before-audit.py': '1930da77c6a31c6a813416063a50efb4ca6bb41d1edaebe5d4f18b2bd54729e9',
}
INFO_SHA = ('replay.py',)

RAS_BLOCKS = ('gfx', 'hdp', 'mmhub', 'pcie_bif', 'sdma', 'umc')
BUSES = ('0c', '45', '48')


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_plan():
    rows = []
    prefix = 249984
    trial = arm = None
    for line in (S4 / 'live.plan').read_text().splitlines():
        if line.startswith('short'):
            prefix = 8160
            continue
        if line.startswith('variant'):
            _, trial, arm = line.split()
            continue
        _, op, label, c, k, n, sc = line.split()
        rows.append((trial, arm, op, label, prefix, int(c), int(k), int(n), float(sc)))
    return rows


def load_private_sizes():
    sizes = []
    with (REL / 'production/fixture/private.bin').open('rb') as f:
        for _ in range(10):
            n = struct.unpack('<I', f.read(4))[0]
            sizes.append(n)
            f.seek(n * 4, 1)
    return sizes


def make_text_tokens(text: str):
    ids = TOK.encode(text)
    assert ids and all(0 <= x < 262144 for x in ids)
    return ids


# Precompute valid token sequences once
WORD_TOK = make_text_tokens('hello')[0]
WS_TOK = make_text_tokens('   ')[0]
RECALL_IDS = make_text_tokens('conductor 70dc 74dc') + [EOS]


def build_answer_ids(hidden_n: int, vis_n: int, ended: str, max_n: int, blank_visible: bool = False):
    """Build [THINK] + hidden_n + [/THINK] + vis + (EOS if eos else truncated)."""
    assert hidden_n >= 1 and vis_n >= 1
    vis_tok = WS_TOK if blank_visible else WORD_TOK
    ids = [THINK] + [WORD_TOK] * hidden_n + [END_THINK] + [vis_tok] * vis_n
    if ended == 'eos':
        ids.append(EOS)
        assert len(ids) <= max_n
    else:
        assert ended == 'length'
        if len(ids) < max_n:
            ids.extend([vis_tok] * (max_n - len(ids)))
        ids = ids[:max_n]
        assert ids[-1] != EOS
    return ids


def make_ras_text(ts: float) -> str:
    lines = [f'{ts:.3f}']
    for b in BUSES:
        for blk in RAS_BLOCKS:
            name = blk + '_err_count'
            if blk == 'umc':
                d = "{'ue': 0, 'ce': 0, 'de': 0}"
            else:
                d = "{'ue': 0, 'ce': 0}"
            lines.append(f'{b} {name} {d}')
    return '\n'.join(lines) + '\n'


def write_sandbox(sbx: Path, plan, priv_sizes, mutator=None):
    """Create a complete synthetic 173-turn sandbox executing copied analyze.py + integrity.py."""
    if sbx.exists():
        shutil.rmtree(sbx)
    sbx.mkdir(parents=True)

    # Copy analyze.py untouched; copy integrity.py with ONLY release path redirected read-only
    shutil.copy2(S4 / 'analyze.py', sbx / 'analyze.py')
    int_src = (S4 / 'integrity.py').read_text()
    old_line = "r=w.parent.parent/'release/work'"
    assert int_src.count(old_line) == 1
    (sbx / 'integrity.py').write_text(int_src.replace(old_line, f"r=Path('{REL}')"))
    shutil.copy2(S4 / 'live.plan', sbx / 'live.plan')

    # Read-only symlinks to inputs/ and batch/
    (sbx / 'inputs').symlink_to(S4 / 'inputs')
    (sbx / 'batch').symlink_to(S4 / 'batch')

    # Minimal offline quality.py stub returning clean teacher/width metrics (no 671MB .f32 reads)
    (sbx / 'quality.py').write_text(
        "def analyze():\n"
        " return {\n"
        "  'base': {'hits': 640, 'kl': 0.0, 'peak': 0.0, 'max_abs': 0.0, 'reproduces': True},\n"
        "  'turbo0': {'hits': 638, 'kl': 0.001, 'peak': 0.01, 'max_abs': 0.01, 'reproduces': True},\n"
        "  'q8': {'hits': 640, 'kl': 0.0, 'peak': 0.0, 'max_abs': 0.0, 'widths': {20: [True, 640, 0.0, 0.0, 0.0], 30: [True, 640, 0.0, 0.0, 0.0]}},\n"
        "  'turbo': {'hits': 638, 'kl': 0.001, 'peak': 0.01, 'max_abs': 0.01, 'widths': {20: [True, 638, 0.001, 0.01, 0.01], 30: [True, 638, 0.001, 0.01, 0.01]}},\n"
        "  'max': {'hits': 630, 'kl': 0.005, 'peak': 0.02, 'max_abs': 0.02, 'widths': {20: [True, 630, 0.005, 0.02, 0.02], 30: [True, 630, 0.005, 0.02, 0.02]}},\n"
        " }\n"
    )

    arm_speed = {
        'base': 1.00,
        'q8': 1.05,
        'turbo0': 1.10,
        'turbo': 1.15,
        'max': 1.20,
    }
    direct_base_ids = [WORD_TOK] * 256
    native_base_ids = [WORD_TOK] * 256
    ans_off_ids = build_answer_ids(hidden_n=120, vis_n=20, ended='eos', max_n=732)
    ans_on_ids = build_answer_ids(hidden_n=40, vis_n=20, ended='eos', max_n=732)

    state = {
        'pre_ts': 100.0,
        'post_ts': 200.0,
        'vr_samples': [(101.0 + i * 2.0, 115) for i in range(10)],
        'health_samples': [[101.5 + i * 2.0, [28.0, 28.0, 28.0], {'0c': [70.0, 60.0], '45': [70.0, 60.0], '48': [70.0, 60.0]}] for i in range(10)],
        'release_line': 'cards released in 12 ms: 3 queues, 5 blocks, 0 errors',
        'turn_vr': 115,
        'cool_vr': 112,
        'queue': {'mode': 'managed', 'jobs': [], 'queue_clear_cards': [0, 1, 2]},
        'receipt': {'cards': [0, 1, 2], 'power_cap': 175, 'mclk_mhz': 1140},
    }

    log_lines = []
    for idx, (trial, arm, op, label, prefix, c, k, n, sc) in enumerate(plan):
        log_lines.append(f'S4_COOL 118 {state["cool_vr"]} 100.0')
        log_lines.append(f'S4_ARM {idx} {trial} {arm} {op} {label} {prefix} {c} {k} {n} {sc}')
        if op in ('step', 'tags'):
            flags = 1 if op == 'tags' else 0
            log_lines.append(f'S4_STEP {k} {n} {flags} 10.5 1')
            log_lines.append(f'S4_DONE {idx} 100.0 0.0 {state["turn_vr"]}')
            continue
        if op == 'teacher':
            log_lines.append(f'S4_DONE {idx} 100.0 0.0 {state["turn_vr"]}')
            continue

        log_lines.append('thermal pause_ms=0.0')
        rows = []
        for i in range(c):
            req = priv_sizes[i] if op == 'native' else prefix + (S4 / 'inputs' / f'{label}.{i}.ids').stat().st_size // 4
            spd = arm_speed[arm]
            if op == 'native':
                ids = list(native_base_ids)
                rounds = 51
                decode_ms = (len(ids) - 1) * 10.0 / spd
                first, full = 10.0, decode_ms
            elif op == 'direct':
                ids = list(direct_base_ids)
                rounds = 51
                decode_ms = (len(ids) - 1) * 10.0 / spd
                first, full = 10.0, decode_ms
            elif op == 'recall':
                ids = list(RECALL_IDS)
                rounds = max(1, len(ids) - 1)
                decode_ms = (len(ids) - 1) * 10.0 / spd
                first, full = 10.0, decode_ms
            elif op == 'answer':
                ids = list(ans_on_ids if sc == 0.85 else ans_off_ids)
                rounds = max(1, (len(ids) - 1) // 2)
                # scale=0.85 strictly faster full and higher effective
                decode_ms = (len(ids) - 1) * 10.0 / spd
                if sc == 0.85:
                    first, full = 100.0, 200.0
                else:
                    first, full = 300.0, 500.0
            else:
                raise AssertionError(op)

            rec = dict(
                idx=idx, trial=trial, arm=arm, op=op, label=label, prefix=prefix, c=c, k=k, n=n, sc=sc, i=i,
                ids=ids, rounds=rounds, decode_ms=decode_ms, wall=decode_ms + 1.0,
                first=first, full=full, req=req,
            )
            if mutator:
                mutator('row', rec, state)
            rows.append(rec)

        for rec in rows:
            ids = rec['ids']
            rounds = rec['rounds']
            decode_ms = rec['decode_ms']
            wall = rec['wall']
            ver = decode_ms * 0.8
            launch = decode_ms * 0.1
            append = decode_ms - ver - launch
            accepted = len(ids) - 1 - rounds
            row_json = {
                'id': rec['i'],
                'lane': rec['i'],
                'lanes': 10,
                'chunk': 32,
                'spec': 'mtp' if rec['k'] else 'off',
                'prompt_tokens': rec['req'],
                'cached_tokens': rec['prefix'],
                'prefill_ms': 1.0,
                'decode_ms': decode_ms,
                'accepted': accepted,
                'steps_by_rows': [rounds],
                'ids': ids,
                'ended': 'eos' if ids[-1] == EOS else 'length',
            }
            log_lines.append(f'ANSWER {rec["i"]} {rec["first"]} {rec["full"]}')
            log_lines.append(f'WALL {rec["i"]} {wall} {ver} {launch} {append}')
            log_lines.append('VJ_M5N_RESULT ' + json.dumps(row_json))
        log_lines.append(f'S4_DONE {idx} 100.0 0.0 {state["turn_vr"]}')

    log_lines.append(state['release_line'])
    log_lines.append('S4_COMPLETE 79 173')

    (sbx / 'live.log').write_text('\n'.join(log_lines) + '\n')
    (sbx / 'health.jsonl').write_text('\n'.join(json.dumps(x) for x in state['health_samples']) + '\n')
    (sbx / 'health.jsonl.vr').write_text('\n'.join(f'{ts} {v}' for ts, v in state['vr_samples']) + '\n')
    (sbx / 'pre.ras').write_text(make_ras_text(state['pre_ts']))
    (sbx / 'post.ras').write_text(make_ras_text(state['post_ts']))
    (sbx / 'post.queue').write_text(json.dumps(state['queue']))
    (sbx / 'server.out').write_text('GRANT ' + repr(state['receipt']) + '\n')


def run_analyze(sbx: Path):
    env = dict(os.environ)
    env['VJ_ALLOW_GPU'] = '0'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    p = subprocess.run(['python3', '-IB', 'analyze.py'], cwd=sbx, env=env, capture_output=True, text=True, timeout=30)
    if p.returncode != 0:
        raise RuntimeError(f'analyze.py failed ({p.returncode}):\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}')
    return (
        json.loads((sbx / 'promotion.json').read_text()),
        json.loads((sbx / 'parity.json').read_text()),
        json.loads((sbx / 'times.json').read_text()),
        json.loads((sbx / 'health.json').read_text()),
    )


def static_audit(plan):
    print('=== 1. STATIC & HASH AUDIT ===')
    for name, exp in EXPECTED_SHA.items():
        got = sha256(S4 / name)
        assert got == exp, f'SHA mismatch for {name}: {got} != {exp}'
        print(f'SHA256 {name}: {got} (OK)')
    for name in INFO_SHA:
        print(f'INFO SHA256 {name}: {sha256(S4 / name)} (observed, changed during live run)')

    an_src = (S4 / 'analyze.py').read_text()
    int_src = (S4 / 'integrity.py').read_text()
    qu_src = (S4 / 'quality.py').read_text()
    sc_src = (S4 / 'score.py').read_text()

    # No automatic install/promotion imports or calls in analyze.py, integrity.py, quality.py
    for name, src in (('analyze.py', an_src), ('integrity.py', int_src), ('quality.py', qu_src)):
        tree = ast.parse(src)
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
        forbidden = {'subprocess', 'shutil', 'urllib', 'requests', 'socket', 'http'}
        assert not (imports & forbidden), f'{name} imports {imports & forbidden}'
    print('PASS: analyze.py, integrity.py, quality.py have no subprocess/shutil/network imports')

    assert 'allow_nan=False' in qu_src
    print('PASS: quality.py now writes quality.json with allow_nan=False')

    assert "'self_direct_prose_c10_only'" in an_src
    assert "'self_max_direct_recall_and_active_english'" in an_src
    assert "ok['parity']" not in an_src
    print('PASS: analyze.py removes unqualified ok["parity"] and scopes q8/turbo vs max')

    assert "if p==249984:ok['concise_'+cohort]=win" in an_src
    assert 'concise_8160' not in an_src and 'speed_8160' not in an_src and 'native_8160' not in an_src
    print('PASS: analyze.py restricts concise/speed/native ok keys to p==249984')

    if "data['vr']<126" in an_src and "0<hw['vr']<122" in int_src:
        print('INFO: analyze.py:91 still has redundant data["vr"]<126, tightened by integrity.check_health hw["vr"]<122')

    # Check locked score.py remains unchanged and documented defects intact (static only, never executed)
    assert 'submit-wave' in sc_src and "'S4_COMPLETE '" in sc_src and "len(q['ids'])==256" in sc_src and 'runs[0]' in sc_src
    print('PASS: locked score.py unchanged & unexecuted; documented defects verified statically')

    # live.plan counts and k=0 scope
    resp_turns = [r for r in plan if r[2] in ('native', 'direct', 'answer', 'recall')]
    assert len(plan) == 173 and len(resp_turns) == 132
    expected_k0 = {
        'base': set(),
        'turbo0': set(),
        'q8': {('direct', 'prose', 8160, 10, 0.0), ('direct', 'prose', 249984, 10, 0.0)},
        'turbo': {('direct', 'prose', 8160, 10, 0.0), ('direct', 'prose', 249984, 10, 0.0)},
        'max': (
            {('direct', lbl, p, c, 0.0) for lbl in ('prose', 'code', 'edit') for p in (8160, 249984) for c in (8, 10)}
            | {('recall', 'facts', 249984, 10, sc) for sc in (0.0, 0.85)}
            | {('answer', 'think_mix', p, c, 0.85) for p in (8160, 249984) for c in (8, 10)}
        ),
    }
    for arm, exp_set in expected_k0.items():
        got_set = {(r[2], r[3], r[4], r[5], r[8]) for r in resp_turns if r[1] == arm and r[6] == 0}
        assert got_set == exp_set, f'{arm} k=0 mismatch: {got_set ^ exp_set}'
        print(f'PASS: live.plan {arm} k=0 count={len(got_set)}')
    assert not any(r[1] == 'turbo0' and r[4] == 8160 for r in plan)
    print('PASS: live.plan turbo0 has no 8160 turns')


def snapshot_live_log():
    print('\n=== 2. READ-ONLY LIVE.LOG SNAPSHOT ===')
    txt = (S4 / 'live.log').read_text()
    n_arm = len(re.findall(r'^S4_ARM ', txt, re.M))
    n_done = len(re.findall(r'^S4_DONE ', txt, re.M))
    comp = re.findall(r'^S4_COMPLETE .*', txt, re.M)
    print(f'Snapshot: S4_ARM={n_arm} S4_DONE={n_done} S4_COMPLETE={comp}')
    cur = None
    shorts = []
    for line in txt.splitlines():
        if line.startswith('S4_ARM '):
            p = line.split()
            cur = (int(p[1]), p[2], p[3], p[4], p[5], int(p[6]), int(p[7]), int(p[8]))
        elif line.startswith('VJ_M5N_RESULT ') and cur and cur[3] == 'native':
            q = json.loads(line.split(' ', 1)[1])
            if len(q['ids']) != 256:
                shorts.append((cur[0], cur[2], cur[6], q['id'], len(q['ids']), 'eos' if q['ids'][-1] == 2 else 'length'))
    print(f'Short native rows (must be rejected by locked score.py len==256): {shorts}')
    assert (49, 'max', 8, 5, 146, 'eos') in shorts and (50, 'max', 10, 5, 146, 'eos') in shorts
    assert not (S4 / '__pycache__').exists()
    print('PASS: native max #5 length 146 eos confirmed; no swarm4/__pycache__')


def synthetic_tests(plan, priv_sizes):
    print('\n=== 3. SYNTHETIC SANDBOX TESTS (REAL analyze.py + integrity.py) ===')

    # Baseline
    sbx = SBX_ROOT / 'baseline'
    write_sandbox(sbx, plan, priv_sizes)
    promo, par, times, hw = run_analyze(sbx)
    assert all(promo[a]['eligible'] for a in promo), {a: promo[a]['checks'] for a in promo}
    assert hw['ok'] is True
    assert not any('8160' in k for a in promo for k in promo[a]['checks'])
    assert 'parity' not in promo['q8']['checks'] and 'parity' not in promo['turbo']['checks'] and 'parity' not in promo['max']['checks']
    assert promo['q8']['checks']['self_direct_prose_c10_only'] is True
    assert promo['turbo']['checks']['self_direct_prose_c10_only'] is True
    assert promo['max']['checks']['self_max_direct_recall_and_active_english'] is True
    assert promo['max']['checks']['raw_recall'] is True and promo['max']['checks']['all_raw'] is True
    assert par['cross_width']['eight_vs_ten_raw'] is True and par['cross_width']['raw_turns'] == 22
    by_arm = {}
    for entry in par['covered_cases']:
        by_arm.setdefault(entry['arm'], []).append(entry)
    assert len(by_arm['q8']) == 2 and len(by_arm['turbo']) == 2 and len(by_arm['max']) == 18
    for arm in ('q8', 'turbo', 'max'):
        assert sum(e['tokens'] for e in by_arm[arm]) == par['checked'][arm] == par['exact'][arm]
    assert times['caps'] == []
    assert promo['turbo']['8160-C8']['comparison'] == '8K is supplemental. No golden Turbo rate measured.'
    assert 'control' in promo['q8']['8160-C8']
    print('PASS [baseline]: all 5 arms eligible=True; no 8160 gate keys; scoped parity labels & covered_cases match exact tokens (q8=2, turbo=2, max=18, total=22)')

    # P1 #1a: 250K-C10 row0 eos->length, rows 1..8 length->length, row9 eos->eos faster
    def mut_caps_regress(kind, rec, state):
        if rec['arm'] == 'q8' and rec['op'] == 'answer' and rec['prefix'] == 249984 and rec['c'] == 10:
            if rec['i'] == 0 and rec['sc'] == 0.85:
                rec['ids'] = build_answer_ids(40, 20, 'length', 732)
                rec['rounds'] = (len(rec['ids']) - 1) // 2
                rec['decode_ms'] = (len(rec['ids']) - 1) * 10.0 / 1.05
                rec['wall'] = rec['decode_ms'] + 1.0
                rec['first'], rec['full'] = 100.0, 200.0
            elif 1 <= rec['i'] <= 8:
                rec['ids'] = build_answer_ids(40 if rec['sc'] == 0.85 else 120, 20, 'length', 732)
                rec['rounds'] = (len(rec['ids']) - 1) // 2
                rec['decode_ms'] = (len(rec['ids']) - 1) * 10.0 / 1.05
                rec['wall'] = rec['decode_ms'] + 1.0

    sbx = SBX_ROOT / 'p1_1a_caps_regress'
    write_sandbox(sbx, plan, priv_sizes, mut_caps_regress)
    promo, par, times, hw = run_analyze(sbx)
    c10 = promo['q8']['concise']['249984-C10']
    assert len(times['caps']) == 9 and c10['regressed'] == [0] and c10['pairs'] == 1
    assert c10['all_pairs_fast_and_complete'] is False
    assert promo['q8']['checks']['concise_249984-C10'] is False and promo['q8']['eligible'] is False
    print('RESOLVED P1#1 [caps + eos->length regression]: 9/10 capped (row0 regressed), pairs=1 -> concise_249984-C10=False, eligible=False')

    # P1 #1b: 250K-C8 row0 length->eos (no regression, but capped_0=1 -> pairs=7<8)
    def mut_cap_on_off(kind, rec, state):
        if rec['arm'] == 'q8' and rec['op'] == 'answer' and rec['prefix'] == 249984 and rec['c'] == 8 and rec['i'] == 0 and rec['sc'] == 0.0:
            rec['ids'] = build_answer_ids(120, 20, 'length', 732)
            rec['rounds'] = (len(rec['ids']) - 1) // 2
            rec['decode_ms'] = (len(rec['ids']) - 1) * 10.0 / 1.05
            rec['wall'] = rec['decode_ms'] + 1.0

    sbx = SBX_ROOT / 'p1_1b_cap_off'
    write_sandbox(sbx, plan, priv_sizes, mut_cap_on_off)
    promo, par, times, hw = run_analyze(sbx)
    c8 = promo['q8']['concise']['249984-C8']
    assert c8['regressed'] == [] and c8['capped_0'] == 1 and c8['pairs'] == 7
    assert promo['q8']['checks']['concise_249984-C8'] is False and promo['q8']['eligible'] is False
    print('RESOLVED P1#1 [scale=0 cap, no regression]: capped_0=1, pairs=7/8 -> concise_249984-C8=False, eligible=False')

    # P1 #1c: 250K-C10 blank/whitespace visible text on eos
    def mut_blank_vis(kind, rec, state):
        if rec['arm'] == 'turbo' and rec['op'] == 'answer' and rec['prefix'] == 249984 and rec['c'] == 10 and rec['i'] == 2 and rec['sc'] == 0.85:
            rec['ids'] = build_answer_ids(40, 5, 'eos', 732, blank_visible=True)
            rec['rounds'] = (len(rec['ids']) - 1) // 2
            rec['decode_ms'] = (len(rec['ids']) - 1) * 10.0 / 1.15
            rec['wall'] = rec['decode_ms'] + 1.0

    sbx = SBX_ROOT / 'p1_1c_blank_vis'
    write_sandbox(sbx, plan, priv_sizes, mut_blank_vis)
    promo, par, times, hw = run_analyze(sbx)
    tc10 = promo['turbo']['concise']['249984-C10']
    assert tc10['regressed'] == [2] and tc10['capped_85'] == 1 and len(times['caps']) == 1
    assert promo['turbo']['checks']['concise_249984-C10'] is False and promo['turbo']['eligible'] is False
    print('RESOLVED P1#1 [whitespace visible on eos]: capped_85=1, regressed=[2] -> concise_249984-C10=False, eligible=False')

    # P1 #2: 8K concise fails with regression & caps & slower timing; 250K C8/C10 pass
    def mut_8k_concise_fail(kind, rec, state):
        if rec['arm'] == 'q8' and rec['op'] == 'answer' and rec['prefix'] == 8160:
            if rec['i'] == 0 and rec['sc'] == 0.85:
                rec['ids'] = build_answer_ids(200, 10, 'length', 732)
                rec['rounds'] = (len(rec['ids']) - 1) // 2
                rec['decode_ms'] = (len(rec['ids']) - 1) * 10.0 / 1.05
                rec['wall'] = rec['decode_ms'] + 1.0
                rec['first'], rec['full'] = 700.0, 900.0
            elif rec['sc'] == 0.85:
                rec['first'], rec['full'] = 700.0, 900.0

    sbx = SBX_ROOT / 'p1_2_8k_concise'
    write_sandbox(sbx, plan, priv_sizes, mut_8k_concise_fail)
    promo, par, times, hw = run_analyze(sbx)
    assert promo['q8']['concise']['8160-C8']['all_pairs_fast_and_complete'] is False
    assert promo['q8']['concise']['8160-C10']['all_pairs_fast_and_complete'] is False
    assert len(times['caps']) == 2
    assert 'concise_8160-C8' not in promo['q8']['checks'] and 'concise_8160-C10' not in promo['q8']['checks']
    assert promo['q8']['eligible'] is True
    print('RESOLVED P1#2 [8K concise supplemental]: 8160 C8/C10 regress+cap+slower, yet q8.eligible=True (250K C8/C10 pass)')

    # P1 #3b: 1-token mismatch in q8 8160 direct prose C10 raw parity
    def mut_q8_8k_parity(kind, rec, state):
        if rec['arm'] == 'q8' and rec['op'] == 'direct' and rec['label'] == 'prose' and rec['prefix'] == 8160 and rec['c'] == 10 and rec['k'] == 2 and rec['i'] == 0:
            rec['ids'] = [WORD_TOK + 1] + [WORD_TOK] * 255

    sbx = SBX_ROOT / 'p1_3_q8_8k_mismatch'
    write_sandbox(sbx, plan, priv_sizes, mut_q8_8k_parity)
    promo, par, times, hw = run_analyze(sbx)
    assert promo['q8']['checks']['self_direct_prose_c10_only'] is False and promo['q8']['eligible'] is False
    assert len(par['errors']) == 1 and par['exact']['q8'] == par['checked']['q8'] - 256
    print('INFO/PASS [q8 parity mismatch at 8160]: self_direct_prose_c10_only=False, eligible=False (raw parity covers both 249984 and 8160 scheduled k=0)')

    # P1 #3c: 1-token mismatch in max active answer 249984 C8 sc=0.85
    def mut_max_ans_parity(kind, rec, state):
        if rec['arm'] == 'max' and rec['op'] == 'answer' and rec['prefix'] == 249984 and rec['c'] == 8 and rec['k'] == 2 and rec['sc'] == 0.85 and rec['i'] == 0:
            rec['ids'][0] = WORD_TOK  # replace [THINK] with valid token while preserving len/bounds

    sbx = SBX_ROOT / 'p1_3_max_ans_mismatch'
    write_sandbox(sbx, plan, priv_sizes, mut_max_ans_parity)
    promo, par, times, hw = run_analyze(sbx)
    assert promo['max']['checks']['self_max_direct_recall_and_active_english'] is False and promo['max']['eligible'] is False
    print('PASS [max active answer mismatch]: self_max_direct_recall_and_active_english=False, eligible=False')

    # Short native: max stays eligible, q8 fails native_249984-C8
    def mut_short_native_max(kind, rec, state):
        if rec['arm'] == 'max' and rec['op'] == 'native' and rec['c'] == 8 and rec['i'] == 5:
            rec['ids'] = [WORD_TOK] * 145 + [EOS]
            rec['rounds'] = 29
            rec['decode_ms'] = 145 * 10.0 / 1.20
            rec['wall'] = rec['decode_ms'] + 1.0

    sbx = SBX_ROOT / 'short_native_max'
    write_sandbox(sbx, plan, priv_sizes, mut_short_native_max)
    promo, *_ = run_analyze(sbx)
    assert promo['max']['eligible'] is True
    print('PASS [short native max]: max len=146 eos keeps max.eligible=True')

    def mut_short_native_q8(kind, rec, state):
        if rec['arm'] == 'q8' and rec['op'] == 'native' and rec['c'] == 8 and rec['i'] == 5:
            rec['ids'] = [WORD_TOK] * 145 + [EOS]
            rec['rounds'] = 29
            rec['decode_ms'] = 145 * 10.0 / 1.05
            rec['wall'] = rec['decode_ms'] + 1.0

    sbx = SBX_ROOT / 'short_native_q8'
    write_sandbox(sbx, plan, priv_sizes, mut_short_native_q8)
    promo, *_ = run_analyze(sbx)
    assert promo['q8']['checks']['native_249984-C8'] is False and promo['q8']['eligible'] is False
    print('PASS [short native q8]: q8 len=146 eos sets native_249984-C8=False, eligible=False')

    # Health tightening checks (previously P2 gaps)
    for label, fn in (
        ('blocks=0', lambda k, r, s: s.__setitem__('release_line', 'cards released in 12 ms: 3 queues, 0 blocks, 0 errors')),
        ('post<pre', lambda k, r, s: s.__setitem__('post_ts', 50.0)),
        ('vr=0', lambda k, r, s: s.__setitem__('vr_samples', [(101.0 + i * 2.0, 0 if i == 0 else 115) for i in range(10)])),
        ('vr=122', lambda k, r, s: s.__setitem__('vr_samples', [(101.0 + i * 2.0, 122 if i == 0 else 115) for i in range(10)])),
    ):
        sbx = SBX_ROOT / f'health_{label.replace("=", "_").replace("<", "lt")}'
        write_sandbox(sbx, plan, priv_sizes, fn)
        promo, par, times, hw = run_analyze(sbx)
        assert hw['ok'] is False and all(not promo[a]['eligible'] for a in promo)
        print(f'RESOLVED [health {label}]: hw.ok=False, all eligible=False')

    # Speed gating: 8K slower passes, 250K C8 slower fails
    def mut_q8_8k_slower(kind, rec, state):
        if rec['arm'] == 'q8' and rec['op'] == 'direct' and rec['prefix'] == 8160:
            rec['decode_ms'] = (len(rec['ids']) - 1) * 10.0 / 0.8
            rec['wall'] = rec['decode_ms'] + 1.0

    sbx = SBX_ROOT / 'speed_8k_slower'
    write_sandbox(sbx, plan, priv_sizes, mut_q8_8k_slower)
    promo, *_ = run_analyze(sbx)
    assert promo['q8']['eligible'] is True
    print('PASS [speed 8K slower]: q8.eligible=True (8K supplemental)')

    def mut_q8_250k_slower(kind, rec, state):
        if rec['arm'] == 'q8' and rec['op'] == 'direct' and rec['prefix'] == 249984 and rec['c'] == 8:
            rec['decode_ms'] = (len(rec['ids']) - 1) * 10.0 / 0.9
            rec['wall'] = rec['decode_ms'] + 1.0

    sbx = SBX_ROOT / 'speed_250k_c8_slower'
    write_sandbox(sbx, plan, priv_sizes, mut_q8_250k_slower)
    promo, *_ = run_analyze(sbx)
    assert promo['q8']['checks']['speed_249984-C8'] is False and promo['q8']['eligible'] is False
    print('PASS [speed 250K C8 slower]: speed_249984-C8=False, eligible=False')


def main():
    os.environ['VJ_ALLOW_GPU'] = '0'
    plan = load_plan()
    priv_sizes = load_private_sizes()
    static_audit(plan)
    snapshot_live_log()
    synthetic_tests(plan, priv_sizes)
    assert not (S4 / '__pycache__').exists()
    print('\nALL_DECISION_CHECKS_PASSED')


if __name__ == '__main__':
    main()
