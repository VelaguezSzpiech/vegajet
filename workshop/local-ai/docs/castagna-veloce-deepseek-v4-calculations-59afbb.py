#!/usr/bin/env python3
"""Arithmetic scenarios, NOT runtime predictions. See companion research report.
Header constants: antirez/deepseek-v4-gguf @ e7f04037032990db0346398d249baf9fb9df1ccc.
Partition rules: benpeterson40/castagna-veloce @ 3483d462715d61f21ed5877836be35a724446359.
No downloads, GPU access, third-party dependencies, or filesystem changes.
"""
import math

GIB = 2**30
WEIGHTS = {
    'replicated': 1078557020,
    'experts': 77913391104,
    'embedding_cpu': 1059061760,
    'attention': 4951375872,
    'shared': 1149763584,
    'head': 562626560,
}
READ = {
    'replicated': 1069248860,
    'experts': WEIGHTS['experts'] * 6 / 256,
    'attention': WEIGHTS['attention'],
    'shared': WEIGHTS['shared'],
    'head': WEIGHTS['head'],
}
DRAFT = {'replicated': 152210348, 'attention': 320864256,
         'experts': 5435817984, 'shared': 80216064}


def split(n, granularity, cards):
    """Equal-weight boundary rounding from llama-model.cpp:934-951."""
    edges = [0] + [n * j // cards // granularity * granularity
                   for j in range(1, cards)] + [n]
    return [b - a for a, b in zip(edges, edges[1:])]


def critical_bytes(cards):
    return (READ['replicated']
            + READ['experts'] * max(split(2048, 256, cards)) / 2048
            + READ['attention'] * max(split(8, 1, cards)) / 8
            + READ['shared'] * max(split(2048, 64, cards)) / 2048
            + READ['head'] * max(split(129280, 1, cards)) / 129280)


def run():
    assert split(2048, 256, 3) == [512, 768, 768]
    assert split(8, 1, 3) == [2, 3, 3]
    assert sum(WEIGHTS.values()) == 86714775900
    assert sum(DRAFT.values()) == 5989108652
    # Excludes CPU embedding. Replicated GPU tensors stay whole on each card.
    target2 = (sum(WEIGHTS[k] for k in ('experts', 'attention', 'shared', 'head')) / 2
               + WEIGHTS['replicated']) / GIB
    draft2 = (sum(v for k, v in DRAFT.items() if k != 'replicated') / 2
              + DRAFT['replicated']) / GIB
    layer_gib = WEIGHTS['experts'] / 43 / GIB
    print(f'Target payload: {sum(WEIGHTS.values()) / GIB:.6f} GiB')
    print(f'Draft payload: {sum(DRAFT.values()) / GIB:.6f} GiB')
    print(f'TP2 weights/card: target={target2:.6f} GiB; support={draft2:.6f} GiB')
    print(f'TP2 overflow: target={2 * target2 - 64:.6f} GiB; '
          f'with support={2 * (target2 + draft2) - 64:.6f} GiB')
    base = critical_bytes(4)
    for cards in (4, 3, 2):
        cost = critical_bytes(cards)
        ratio = cost / base
        ar = 63.5 / ratio
        speculative = 81.3 / ratio
        print(f'TP{cards}: critical GB={cost / 1e9:.9f}; ratio={ratio:.9f}; '
              f'conditional AR={ar:.3f} t/s; same-ratio DSpark={speculative:.3f} t/s')
    assert round(63.5 * base / critical_bytes(3), 1) == 48.3
    assert round(81.3 * base / critical_bytes(3), 1) == 61.9
    print(f'TP3 compute-dominated prefill scenario: {1160.8 / 1.5:.3f} t/s')
    for fixed in (0, 0.25, 0.5, 0.75, 1):
        ratio = fixed + (1 - fixed) * critical_bytes(3) / base
        print(f'TP3 unchanged-latency fraction={fixed:.2f}: '
              f'AR={63.5 / ratio:.3f}; DSpark same-ratio={81.3 / ratio:.3f}')
    reserve = 2  # Assumed GiB/card, not a measured context/workspace requirement.
    plain_layers = math.ceil((target2 - (32 - reserve)) / (layer_gib / 2))
    draft_layers = math.ceil((target2 + draft2 - (32 - reserve)) / (layer_gib / 2))
    assert (plain_layers, draft_layers) == (13, 16)
    for count, support in ((plain_layers, 0), (draft_layers, draft2)):
        gpu_gib = target2 - count * layer_gib / 2 + support
        print(f'TP2 CPU expert layers={count}; CPU experts={count * layer_gib:.4f} GiB; '
              f'GPU weights including selected support={gpu_gib:.6f} GiB/card')
        assert gpu_gib + reserve <= 32
    flop = plain_layers * 2 * 3 * 4096 * 2048 * 6 / 1e9
    cpu_bytes = plain_layers * READ['experts'] / 43
    gpu_ms = (critical_bytes(2) - cpu_bytes / 2) / base * (1000 / 63.5)
    print(f'TP2 13-layer CPU work={flop:.9f} GFLOP/token; '
          f'CPU reads={cpu_bytes / 1e9:.9f} GB/token; calibrated GPU={gpu_ms:.6f} ms/token')
    for rate in (50, 100, 200, 400):
        cpu_ms = max(flop / rate * 1000, cpu_bytes / 64e9 * 1000)
        print(f'Assumed CPU {rate} effective GFLOP/s: serial AR={1000 / (gpu_ms + cpu_ms):.3f} t/s; '
              f'CPU-only prefill ceiling at that independently assumed rate={rate / flop:.3f} t/s')
    print(f'CPU work required at 1160.8 pp: {flop * 1160.8 / 1000:.6f} TFLOP/s')
    draft_flop = draft_layers * 2 * 3 * 4096 * 2048 * 6 / 1e9
    assert round(draft_flop, 3) == 4.832
    print(f'DSpark target CPU work per verified row={draft_flop:.9f} GFLOP')
    print('CALCULATIONS_PASS: arithmetic only; allocations and throughput NOT runtime-verified')


if __name__ == '__main__':
    run()
