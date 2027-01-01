#!/usr/bin/env python3
"""Restore the hand-tuned W28-W31 Astra winner .hsacos from s3_lanes_w31/overlay_w31_full/
into repo/build-gpu/hsaco/ without touching new W36/W37/W38 kernels, then regenerate
3-column SHA256SUMS and verify 350/350."""
import hashlib
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path('/srv/dev-bulk/vj-ds41-swarm')
W31_DIR = ROOT / 's3_lanes_w31/overlay_w31_full'
W33_LOG = ROOT / 's3_lanes_w33/live_lossless_nvme/server.log'
HSACO_DIR = ROOT / 'repo/build-gpu/hsaco'

# W33 selectors read the packed pitch as part of the expert count. Keep the
# freshly installed strided objects when restoring the older winners.
STRIDED_ROUTERS = {f'vj_router_r{r}k{k}.hsaco' for r in range(1, 7) for k in (3, 6)}

W32_W33_EXTRA = {
    'vj_ds41_fitq_shared.hsaco': ROOT / 's3_lanes_w32/w32_05_astra_raw_m1_120toks_gap_audit_and_kd_fuse/out/vj_ds41_fitq_shared.hsaco',
    'vj_ds41_fitq_verify_shared.hsaco': ROOT / 's3_lanes_w33/w33_02_astra_mtp_delete_w4_act_fuse_shared/out/vj_ds41_fitq_verify_shared.hsaco',
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    w33_loaded = {}
    for m in re.finditer(r'hsaco manifest ok: \(([^,]+), ([0-9a-f]{64})\)', W33_LOG.read_text()):
        w33_loaded[Path(m.group(1)).name] = m.group(2)

    restored = 0
    for name, h33 in sorted(w33_loaded.items()):
        if name in STRIDED_ROUTERS:
            continue
        src = W32_W33_EXTRA.get(name, W31_DIR / name)
        dst = HSACO_DIR / name
        if not (src.is_file() and dst.is_file()):
            continue
        if sha256(src) != h33:
            continue
        if sha256(dst) != h33:
            shutil.copy2(src, dst)
            restored += 1
            print(f'  restored {name:42s} -> {h33[:12]}')

    # Regenerate 3-column SHA256SUMS
    entries = []
    for p in sorted(HSACO_DIR.glob('*.hsaco')):
        entries.append(f'{sha256(p)}  {p.stat().st_size}  {p.name}')
    (HSACO_DIR / 'SHA256SUMS').write_text('\n'.join(entries) + '\n')
    print(f'Restored {restored} W28-W31 Astra winner .hsaco(s); wrote {len(entries)} entries to SHA256SUMS')

    # Verify with hsaco_manifest.py
    subprocess.run(
        ['python3', str(ROOT / 'repo/tools/hsaco_manifest.py'),
         '--root', str(HSACO_DIR), '--verify', '--strict-extra'],
        check=True,
    )


if __name__ == '__main__':
    main()
