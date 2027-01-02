#!/usr/bin/env python3
"""Self-contained multi-slot HY4.1 native pipe benchmark & MRI coverage driver.

Runs inside `guarded.py` under `gpuq run --exclusive --power-cap 175`.
Zero modification to hy41-brakefix-v3.
"""
import argparse
import json
import os
import secrets
import select
import subprocess
import sys
import time
from pathlib import Path

PACK = Path('/srv/dev-bulk/builds/hy41/phase1-1229/v3/passive/build/engines/hy41')
INPUTS = Path('/srv/dev-bulk/builds/hy41/phase1-1229/v3/inputs')
ASSETS = [l.split(maxsplit=1)[1] for l in (PACK / 'models.size').read_text().splitlines()]
CODE_LISTS = ','.join(str(PACK / f'{k}.txt') for k in ('one-base', 'k-attn', 'k-en3', 'k-walk', 'k-en3-rt', 'k-exp', 'k-one'))
ARM = (PACK / 'arm.txt').read_text().strip()
STOPS = '120025,120000'


def parse_waves(spec: str):
    """Parse comma-separated wave specs: mode:count:depth:budget[:prompt_indices[:cache_mode]]
    budget can be an int (same for all slots) or '+'-separated per-slot ints (e.g. 48+96+144+192).
    cache_mode: 'off' (default) or 'ram' (uses deterministic hex session ID per (depth, idx)).
    """
    dmap = {'3k': 0, '64k': 1, '240k': 2, 'edit': 'edit'}
    waves = []
    for item in spec.split(','):
        item = item.strip()
        if not item:
            continue
        parts = item.split(':')
        mode, count, depth = parts[0], int(parts[1]), dmap[parts[2]]
        budgets = [int(x) for x in parts[3].split('+')] if '+' in parts[3] else [int(parts[3])] * count
        idxs = [int(x) for x in parts[4].split('+')] if len(parts) > 4 else list(range(count))
        cache_mode = parts[5] if len(parts) > 5 else 'off'
        assert len(idxs) == count and len(budgets) == count
        waves.append((mode, count, depth, budgets, idxs, cache_mode))
    return waves


def load_input(depth, idx: int):
    if depth == 'edit':
        codes, ids = json.loads((Path('/srv/dev-bulk/builds/hy41/multi-opt/p4-edit-inputs') / f'edit-{idx}.json').read_text())
        return codes, ids
    codes, ids = json.loads((INPUTS / f'{depth}-{idx}.json').read_text())
    return codes, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', default='/srv/dev-bulk/builds/hy41/multi-opt/build/hy41_flash')
    ap.add_argument('--slot-width', type=int, required=True, choices=(2, 3, 4))
    ap.add_argument('--context', type=int, required=True)
    ap.add_argument('--cache', default='q5', choices=('q5', 'q8'))
    ap.add_argument('--no-draft', action='store_true')
    ap.add_argument('--mod', default=str(PACK / 'mod'))
    ap.add_argument('--pmod', default=str(PACK / 'pmod'))
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--waves', required=True)
    ap.add_argument('--pre-stamp', default='auto')
    ap.add_argument('--mri-all', action='store_true')
    ap.add_argument('--extra-arg', action='append', default=[])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mri_out = out_dir / 'mri_raw.csv'
    if mri_out.exists():
        mri_out.unlink()

    cmd = [
        args.engine,
        '--slot-width', str(args.slot_width),
        '--model', ASSETS[0],
        '--table', ASSETS[1],
        '--table-copy', ASSETS[2],
        '--mod', args.mod,
        '--prompt-mod', args.pmod,
        '--prompt-way', '31',
        '--prompt-rows', '128',
        '--context', str(args.context),
        '--cache', args.cache,
        '--router-bf16',
        '--code-list', CODE_LISTS,
        '--spec-conf', '0.80',
        '--arm', ARM,
        '--check-bounds',
    ]
    if args.no_draft:
        cmd.append('--no-draft')
    else:
        cmd += ['--draft', ASSETS[3], '--draft-q8', ASSETS[4]]
    cmd += args.extra_arg

    ci, co = os.pipe()
    ei, eo = os.pipe()
    cmd += ['--serve', f'{ci}:{eo}']

    env = dict(os.environ)
    env.update({
        'VJ_ALLOW_GPU': '1',
        'VJ_VA_SLIDE': '1',
        'VJ_HY41_RMP': '1',
        'VJ_HY41_FAR_QUERY': '1',
        'VJ_HY41_DIRECT': '4',
        'VJ_HY41_LOAD': 'fast',
        'VJ_CODE_VRAM': '1',
        'VJ_VRAM_KERNARG': '1',
        'HY41_TRACE_COMMITTED': '2',
        'HY41_RESET_FAR_PADDING': '1',
        'HY41_MRI_OUT': str(mri_out),
        'HY41_PRE_STAMP': args.pre_stamp,
        'HY41_PRE_INTERVALS': '1',
    })
    if args.mri_all:
        env['HY41_MRI_ALL'] = '1'
    env.pop('VJ_HY41_FAR_ONE', None)
    env.pop('VJ_HY41_EARLY_CHECK', None)

    engine_log = out_dir / 'engine.stdout.log'
    waves = parse_waves(args.waves)
    results = []

    with engine_log.open('wb') as logf:
        proc = subprocess.Popen(
            cmd, env=env, pass_fds=(ci, eo),
            stdin=subprocess.DEVNULL, stdout=logf, stderr=sys.stderr,
        )
        os.close(ci)
        os.close(eo)

        to_engine = os.fdopen(co, 'wb', buffering=0)
        from_engine = os.fdopen(ei, 'rb', buffering=0)
        buf = b''

        def read_line(timeout=1800.0):
            nonlocal buf
            deadline = time.monotonic() + timeout
            while b'\n' not in buf:
                if proc.poll() is not None:
                    raise RuntimeError(f'engine exited early rc={proc.returncode}')
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError('engine pipe read timeout')
                r, _, _ = select.select([from_engine], [], [], min(1.0, rem))
                if r:
                    chunk = os.read(from_engine.fileno(), 65536)
                    if not chunk:
                        raise RuntimeError('engine pipe EOF')
                    buf += chunk
            nl = buf.index(b'\n')
            line = buf[:nl].decode('ascii')
            buf = buf[nl + 1:]
            return line

        try:
            ready = read_line(timeout=600.0)
            print(f'[driver] {ready}', flush=True)
            assert ready == f'READY {args.context} {args.slot_width}', f'unexpected READY: {ready}'

            next_id = 100000000000
            for w_idx, (mode, count, depth, budgets, idxs, cache_mode) in enumerate(waves):
                t_wave0 = time.monotonic()
                active = {}
                for idx, budget in zip(idxs, budgets):
                    req_id = next_id
                    next_id += 1
                    codes, ids = load_input(depth, idx)
                    tag = secrets.token_hex(16)
                    policy = f'ram:a{depth:02x}{idx:02x}' if cache_mode == 'ram' else 'off'
                    line = f'GEN {req_id} {budget} 0 {STOPS} {len(ids)} ' + ' '.join(map(str, ids)) + f' {policy} {tag}\n'
                    to_engine.write(line.encode('ascii'))
                    active[str(req_id)] = {
                        'wave': w_idx, 'mode': mode, 'count': count, 'depth': depth,
                        'idx': idx, 'prompt_len': len(ids), 'budget': budget,
                        'codes': codes, 'tokens': [], 't_submit': time.monotonic(),
                        't_start': None, 't_first_tok': None, 't_end': None,
                        'end_line': None, 'read_progress': [],
                    }
                while active:
                    line = read_line(timeout=3600.0)
                    parts = line.split(' ')
                    kind = parts[0]
                    rid = parts[1]
                    rec = active[rid]
                    now = time.monotonic()
                    if kind == 'READ':
                        rec['read_progress'].append((int(parts[2]), int(parts[3]), float(parts[4])))
                    elif kind == 'START':
                        rec['t_start'] = now
                    elif kind == 'TOK':
                        if rec['t_first_tok'] is None:
                            rec['t_first_tok'] = now
                        rec['tokens'].append(int(parts[2]))
                    elif kind == 'END':
                        rec['t_end'] = now
                        rec['end_line'] = line
                        rec['ttft_s'] = (rec['t_first_tok'] - rec['t_submit']) if rec['t_first_tok'] else None
                        rec['wall_s'] = rec['t_end'] - rec['t_submit']
                        results.append(rec)
                        del active[rid]
                        print(f'[driver] wave={w_idx} mode={mode} c={count} d={depth} idx={rec["idx"]} '
                              f'toks={len(rec["tokens"])} ttft={rec["ttft_s"]:.2f}s wall={rec["wall_s"]:.2f}s {line}',
                              flush=True)
                    else:
                        raise RuntimeError(f'unexpected line: {line}')
                print(f'[driver] wave={w_idx} done in {time.monotonic() - t_wave0:.2f}s', flush=True)
        finally:
            try:
                to_engine.close()
            except OSError:
                pass
            rc = proc.wait(timeout=60)
            from_engine.close()
            print(f'[driver] engine exited rc={rc}', flush=True)
            if rc != 0:
                raise SystemExit(rc)

    # Save summary JSON
    (out_dir / 'results.json').write_text(json.dumps(results, indent=2))
    print(f'[driver] saved {len(results)} results to {out_dir / "results.json"}', flush=True)


if __name__ == '__main__':
    main()
