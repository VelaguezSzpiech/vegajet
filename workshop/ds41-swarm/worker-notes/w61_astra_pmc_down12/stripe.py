from pathlib import Path
s=Path('panel.hip').read_text().replace('ld_b16<0>(rs, off + 384 + 2 * k)','ld_b32<0>(rs, off + 384 + 2 * (k & ~1u))').replace('    int d;', '''    // Defer W4 half selection until consumption so activation loads can pass the meta burst.
    if constexpr (S) w.meta >>= (threadIdx.x & 1) * 16;
    int d;''').replace('[144]', '[192]').replace('start += 6','start += 8').replace('min(n - start, 6u)','min(n - start, 8u)')
Path('stripe.hip').write_text(s)
