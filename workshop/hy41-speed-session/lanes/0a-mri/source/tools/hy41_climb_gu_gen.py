# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import sys
s=Path('ops/kernels/vj_hy41_gu_s64_once.hip').read_text()
def replace(key,v):
    global s
    assert s.count(key)==1
    s=s.replace(key,v)
v=int(sys.argv[1])
if v<16:
    # Verify bijection, including the last active expert and every rotation.
    for e in range(64):
        pairs = (divmod(i,6) if v<8 else (i%8,i//8) for i in range(48))
        assert len({((t+e+v%8*c)%8,c) for t,c in pairs})==48
    if v>=8:
        replace('wave_uniform(rem / 6u)','wave_uniform(rem & 7u)')
        replace('wave_uniform(rem - tg_raw * 6u)','wave_uniform(rem >> 3)')
    replace('(tg_raw + ei + chunk)',f'(tg_raw + ei + {v%8}u * chunk)')
elif 16<=v<32:
    # Four independent changes. Reuse the validated list, start its read
    # before the LDS table, allow scalar coalescing, hoist epilogue arguments.
    if v&1:
        replace('const auto lp = reinterpret_cast<CPtr32>(ka->list);','const auto lp = lp0;')
        replace('const uint32_t c_word = wave_uniform(lp[0]);','const uint32_t c_word = counts;')
    if v&2:
        a=s.index('        const uint32_t task_idx = group;')
        b=s.index('        const uint32_t row_off =',a)
        loads=s[a:b]; s=s[:a]+s[b:]
        replace('    // Load kTab into LDS',loads+'    // Load kTab into LDS')
    if v&4:
        replace('using LateKA = const volatile __attribute__((address_space(4))) GuS64RowsKA*;',
                'using LateKA = const __attribute__((address_space(4))) GuS64RowsKA*;')
    if v&8:
        a=s.index('                for (uint32_t j = 0u; j < p; ++j)')
        b=s.rindex('#pragma nounroll',0,a)
        for field in ('a','x','wt','sync','boost'):
            s=s[:a]+s[a:].replace('ka->'+field,'early_'+field)
        s=s[:b]+''.join(f'                const uint64_t early_{f} = ka->{f};\n' for f in ('a','x','wt','sync','boost'))+s[b:]
elif 32<=v<48:
    # One atomic completion word for two or four nibbles. No mask carry.
    tiles=2 if v&1 else 4
    out_type='uint8_t' if tiles==2 else 'uint16_t'
    stride=(8//tiles, 5, 8, 12)[(v>>1)&3]
    if v&8:
        replace('const auto lp = reinterpret_cast<CPtr32>(ka->list);','const auto lp = lp0;')
        replace('const uint32_t c_word = wave_uniform(lp[0]);','const uint32_t c_word = counts;')
    start=s.index('                            gp<uint32_t>(sync_base + kGuS64RowsNibBoostOff)')
    end=s.index('\n                        }',start)
    s=s[:start]+f'''                            const uint32_t set = tg / {tiles}u;
                            const uint32_t vote = 65536u + (nib << ((tg % {tiles}u) * 4u));
                            auto counter = gp<uint32_t>(sync_base + 4352u) + rs * {stride}u + set;
                            const uint32_t joined = atomic_add_rel(counter, vote) + vote;
                            if ((joined >> 16) == {tiles}u) {{
                                atomic_store_rel(counter, 0u);
                                gp<{out_type}>(ka->boost)[rs * {8//tiles}u + set] = static_cast<{out_type}>(joined);
                            }}'''+s[end:]
else:
    raise ValueError(v)
Path(sys.argv[2]).write_text(s)
