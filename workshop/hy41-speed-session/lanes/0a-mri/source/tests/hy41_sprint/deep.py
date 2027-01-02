"""Synthetic launch smoke only. Skipped history is not meaningful long-context inference."""
import os
from pathlib import Path
import re
import time
import subprocess as sp

LENGTHS = (65536, 200000, 262144, 980144, 1048064)


def cases(work):
    args = []
    for n in LENGTHS:
        path = work / f'at{n}.i32'
        if path.stat().st_size != n * 4:
            raise ValueError(f'wrong fixture size {n}')
        start = ((n - 512) // 128) * 128
        args += ['--case', f'sw-at-{start}:{path}:16:']
    return args


def command(root, live, work, merged, paired):
    ai = Path(os.environ['AI_WORK'])
    x = ai / 'hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S'
    lists = ','.join(str(live / (n + '.txt')) for n in ('one-base', 'k-attn', 'k-en3', 'k-walk', 'k-en3-rt', 'k-exp', 'k-one'))
    switches = ['VJ_HY41_FAR_QUERY=1', 'VJ_HY41_DIRECT=4'] if merged else []
    if merged and (live / 'mod/vj_hy41_rmp.hsaco').is_file():
        launcher = (live / 'hy41_serve.py').read_text()
        for key in ('VJ_HY41_RMP', 'VJ_HY41_FAR_ONE'):
            if f"'{key}': '1'" not in launcher:
                raise ValueError(f'not a reviewed dual-width launcher: {key}')
            switches.append(key + '=1')
    return [root / 'memguard.sh', '20', 'env', 'VJ_HY41_LOAD=fast', 'VJ_CODE_VRAM=1', 'VJ_VRAM_KERNARG=1',
            'LD_PRELOAD=' + str(live / 'overlay.so'), f'HY41_OVERLAY_BASE={x}-00001-of-00002.gguf',
            'HY41_OVERLAY_DIR=' + str(ai / 'hy4.1-flash-unbound-q8-overlay'), 'HY41_OVERLAY_NEED=1', *switches,
            live / 'hy41_flash', '--model', f'{x}-00001-of-00002.gguf', '--table', f'{x}-00002-of-00002.gguf',
            '--table-copy', ai / 'hy41-engram-half/layer1-prefix.bin', '--mod', live / 'mod', '--context', '1048576',
            '--cache', 'q5', '--router-bf16', '--code-list', lists, '--draft',
            ai / 'hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors', '--draft-q8',
            ai / 'hy41-draft-q8/dfly2.1-q8_0.safetensors', '--spec-conf', '0.80', '--prompt-mod', live / 'pmod',
            '--prompt-way', '31' if paired else '26', '--prompt-rows', '128' if paired else '64',
            '--arm', (live / 'arm.txt').read_text().strip(), *cases(work)]


def outputs(log):
    text = log.read_text()
    ids = re.findall(r'^case sw-at-(\d+): (\d+) tokens in, out: ([0-9 ]+)$', text, re.M)
    bits = re.findall(r'^BITS entry 0 case sw-at-(\d+): (\d+) best logits, hash ([0-9a-f]{16})$', text, re.M)
    if tuple(int(n) for _, n, _ in ids) != LENGTHS or [x[0] for x in ids] != [x[0] for x in bits]:
        raise ValueError('incomplete synthetic suffix smoke')
    return ids, bits


def run(cmd, sample, deadline, stop):
    print('Synthetic suffixes only: skipped history is unwritten. No recall or speed claim.', flush=True)
    p = sp.Popen(cmd, start_new_session=True)
    peak = [0] * 3
    try:
        while p.poll() is None:
            if time.time() >= deadline:
                raise RuntimeError('deep smoke deadline')
            peak = list(map(max, peak, sample()))
            time.sleep(.2)
    finally:
        stop(p)
        print('VRAM peak MiB (floor)', peak, flush=True)
    sample()
    if p.returncode:
        raise RuntimeError('synthetic smoke failed')
