<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# VegaJet Live USB appliance (VJ-308)

Boot a stick, get a VegaJet node: in-tree `amdgpu`/KFD kernel, the `vegajet`
package, a first-boot wizard that writes the node config and prints the URL and
API key on the console. No ROCm, no DKMS, no compiler in the image, no weights.

This directory is the recipe. `mkosi` turns it into one GPT disk image:

| File | Role |
|---|---|
| `mkosi.conf` | distro (Debian trixie), pinned snapshot, output format, base packages |
| `mkosi.conf.d/10-gpu.conf` | in-tree kernel + distro `linux-firmware` + radv, no DKMS |
| `mkosi.conf.d/20-vegajet.conf` | the `vegajet` payload and node services |
| `mkosi.repart/*.conf` | ESP (UKI), verity root, `VEGAJET-DATA` persistence |
| `mkosi.postinst.chroot` | `dpkg -i` the CPack DEB, service user, enable the units |
| `mkosi.extra/` | units, `firstboot.sh`, the `serve.sh` launcher, fstab, mDNS record |
| `../tools/live_build.sh` | stages the DEB, runs mkosi, prints SHA-256 |

## Kernel policy: distro kernel, no DKMS

`vegajet doctor` supports kernels **6.12 to 7.0**. The pinned snapshot ships
`linux-image-amd64` 6.12.x with its matching `linux-firmware`, and the image
ships nothing built at boot:

- DKMS needs headers and a compiler at first boot — an immutable image must not
  ship either;
- it can change module behaviour per boot, which the "never change amdgpu module
  params" rule forbids;
- it makes the image non-reproducible.

Kernel and firmware bumps are one reviewed change (`Snapshot=` in `mkosi.conf`
plus `linux-firmware`), validated by the qemu smoke first. `amdgpu` is in-tree;
gfx906 needs no out-of-tree module. The command line sets only
`amdgpu.vm_fragment_size=9` — the value the doctor expects — and deliberately not
`amdgpu.vm_block_size` / `amdgpu.vm_size`.

## Build

Host prerequisites (nothing is installed by this repo): `mkosi >= 25`, one of
`mmdebstrap` / `debootstrap`, root, ~20 GB free.

```bash
# 1. the payload: a normal CPack DEB (GPU build -> gated .hsaco included)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=OFF
cmake --build build -j"$(nproc)"
cpack --config build/CPackConfig.cmake -G DEB

# 2. the image
tools/live_build.sh --deb build/vegajet-0.2.0-x86_64.deb
#   + install -m 0644 build/... live/stage/vegajet.deb
#   + mkosi --directory live --output-dir live/out --force build
#   image: live/out/vegajet-live.raw
#   <sha256>  live/out/vegajet-live.raw
#   <sha256>  live/stage/vegajet.deb

# 3. smoke boot (no GPU needed; expects the marker in the journal)
mkosi --directory live --output-dir live/out qemu
#   ... vegajet-live: installed 0.2.0 ...
```

The wrapper refuses to build without `mkosi` (it prints the raw command and the
install hint instead of doing anything), never installs anything, and only ever
writes to the git-ignored `live/out/` and `live/stage/`. `--dry-run` only prints
the commands, so it works on a host with neither `mkosi` nor a DEB.

Reproducibility: two builds of the same `Snapshot=` and the same DEB must give the
same image SHA-256. `live/out/SHA256SUMS` records both the image and the DEB, so
a stick can be traced to an exact payload.

## Flash

```bash
sudo dd if=live/out/vegajet-live.raw of=/dev/sdX bs=16M oflag=direct status=progress
sync
```

`/dev/sdX` is the whole stick, not a partition. The image is smaller than the
stick: `systemd-repart` grows `VEGAJET-DATA` to fill the remaining space on first
boot (`GrowFileSystem=yes`).

## First boot

`vegajet-firstboot.service` (oneshot, skipped once
`/var/lib/vegajet/firstboot.done` exists):

1. `vegajet doctor --json` — read-only inventory; never opens `/dev/kfd`;
2. `vegajet setup` **dry run** — prints the plan, writes nothing;
3. `vegajet setup --yes` — writes `/var/lib/vegajet/vegajet.toml`;
4. generates the 32-byte API key into `/var/lib/vegajet/vegajet.env` (mode 0640,
   root:`vegajet`) and prints URL + key on the console;
5. `vegajet doctor --report` — anonymised inventory for support and the rig job.

`vegajet setup` is still the VJ-218 python tool (`/usr/lib/vegajet/vegajet_setup.py`),
not a CLI subcommand; when the CLI grows `vegajet setup`, drop the `python3`
prefix in `firstboot.sh` and nothing else changes.

A board with no card visible (qemu, dead GPU) still completes first boot: it
provisions for the reference card so the UI has a plan to show, and re-running
`vegajet setup --yes` after the card is fixed rewrites the config.

## Serving

`vegajet-serve.service` runs as the unprivileged `vegajet` user (groups
`render`+`video`, `/dev/kfd` not covered by `PrivateDevices`), binds
**127.0.0.1:8080**, and reads the API key from the environment file only.

`ExecStart` is `/usr/lib/vegajet/serve.sh`: `vegajet serve` takes the model as a
positional argument and the image ships no weights, so the launcher picks
`$VEGAJET_MODEL` (a drop-in can set it) or else the newest model in
`/var/lib/vegajet/models`, then pins `--host 127.0.0.1 --port 8080`. With no model
it prints the one-line hint below and exits 0, so `Restart=on-failure` does not
loop on a freshly flashed stick.

```bash
ssh -L 8080:127.0.0.1:8080 vegajet@<node>.local    # then http://127.0.0.1:8080/
```

LAN exposure is a deliberate owner action — change `--host` in a drop-in and
restart. Avahi advertises `_http._tcp` on 8080 as `VegaJet on <host>` so the
Windows client can browse for the node even while it is loopback-only.

## Persistence

`VEGAJET-DATA` (ext4, label) mounts at `/var/lib/vegajet` with `nofail`:

| Path | Contents |
|---|---|
| `models/` | `model.GGUF` files the owner drops in (never shipped in the image) |
| `vegajet.toml` | node config written by the wizard |
| `vegajet.env` | API key (root:`vegajet`, 0640) |
| `doctor.json`, `doctor-report.txt` | last inventory, for support |

An A/B root swap never touches this partition.

## Recovery

- **Console:** tty1 is the wizard output; tty2 is a root shell (no password on
  the image — physical access is the credential, as on any live stick).
- **Re-provision:** delete `/var/lib/vegajet/vegajet.toml` and
  `/var/lib/vegajet/firstboot.done`, reboot.
- **Wiped data partition:** `nofail` plus the tmpfs fallback in `firstboot.sh`
  mean the OS still boots and the console block still appears (the key lives in
  RAM only); recreate the partition to get persistence back.
- **No boot at all:** the ESP holds a UKI; `systemd-boot` on tty shows the entry.
  Legacy-BIOS boards boot the same image through the hybrid MBR.

## Board matrix (acceptance: boots on 3 boards)

| # | Board | Setting under test | Status |
|---|---|---|---|
| 1 | consumer board, gfx906 | ReBAR **on** | not yet booted — rig job `ops/rig_jobs/VJ-308.sh` |
| 2 | same board | ReBAR **off**, Above-4G decoding on | not yet booted |
| 3 | server board | IOMMU **enabled** | not yet booted |

Pass per board: boots to `vegajet doctor` clean (no missing-firmware line),
serves one model over the LAN, UI reachable from another machine, and two clean
shutdown/reboot cycles. "Code-complete" until this table is filled from a rig run.

## Secure Boot

The image is unsigned by default. Either disable Secure Boot in firmware or enrol
the project key with `mokutil`; the recipe never ships a keys file. Signing the
UKI is a build-time flag (`SecureBootKey=`/`SecureBootCertificate=` in mkosi), not
a runtime one.

## What is not here

- A/B update slots and `systemd-sysupdate` metadata: C308-5.
- LAN mode, TLS termination: owner action, documented above.
- Weights: never in the image; the UI advisor downloads into `VEGAJET-DATA`.
