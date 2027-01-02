---
name: bios-settings
description: Read or change BIOS setup options on this machine (Gigabyte X399 AORUS PRO, BIOS F3d) from Linux by looking the option up in the extracted IFR and patching the exact bytes of the Setup / AmdSetup / AMD_PBS_SETUP efivars with guards, backup and read-back. Use when the user asks to check, set, change or revert a BIOS/UEFI setting (XMP, C-states, memory interleaving, initial display, PCIe slot options, CSM, ...), or asks what a setup byte means.
---

# BIOS settings via efivars (X399 AORUS PRO, F3d)

The firmware accepts runtime writes to its setup variables (proven 2026-11-24). Changes take
effect at the next boot. **Never reboot on your own; never flash or hex-patch a BIOS/vBIOS.**

## Files

- `ifr_find.py` / `efivar_set.py` in this skill directory.
- IFR dumps (F3d), BIOS archive, UEFIExtract, ifrextractor: `~/local-ai/bios-x399-f3d/`
- Backups of the variables: `~/local-ai/backups/efivars-<timestamp>/`
  (the untouched originals from before any write: `efivars-20261124T0013/`)

| VarStore | efivarfs file | data size |
|---|---|---|
| Setup (Gigabyte/AMI pages) | `Setup-<uuid>` | 0x3BD |
| AmdSetup (AMD CBS) | `AmdSetup-<uuid>` | 0x1C9 |
| AMD_PBS_SETUP | `AMD_PBS_SETUP-<uuid>` | 0x84 |

## Procedure

1. **Version gate.** `cat /sys/class/dmi/id/bios_version` must be `F3d`. Any other version: the
   offsets are invalid. Re-extract first (below) and do not write until that is done.
2. **Look the option up, never guess an offset.**
   `python3 -I ifr_find.py ~/local-ai/bios-x399-f3d/ifr '^Exact Prompt$'`
   Take VarStore, offset, bit size and the option value from the output. If the prompt is not
   found, is ambiguous, or the same name appears in two VarStores, stop and tell the user.
3. **Read and dry-run.** Multi-byte values are little-endian in the hex strings.
   `python3 -I efivar_set.py <file> --size <size> --get <off>[:len] --set <off>:<currenthex>:<newhex>`
   The live byte must be a valid enum value from the IFR. Show the user a table:
   setting | VarStore | offset | current raw + decoded | proposed raw + decoded.
4. **Write only what the user approved**, one variable per call:
   `sudo -n python3 -I efivar_set.py <file> --size <size> --set ... --backup-dir ~/local-ai/backups/efivars-$(date +%Y%m%dT%H%M) --write`
   Add `--require <off>:<hex>` for state that must hold (e.g. Setup `0x37A:01` Above 4G,
   `0x336:03` slot Gen3). The script backs up, clears the immutable flag, does one write,
   restores the flag, reads back and prints the byte diff and SHA-256. Exit 0 = read-back
   matches. A rejection (EPERM/EROFS/EINVAL) is reported, never worked around.
5. **Report** the diff, say that it needs a reboot the user triggers, and how to verify after
   boot. Revert = the same command with old and new swapped (or restore from the backup file).

## Rules

- Hard limits unless the user names the setting explicitly in the current request: Above 4G
  Decoding (Setup 0x37A), Re-Size BAR (0x37B), Video OPROM (0x345), CSM (0x33C), IOMMU, and
  every DRAM/XMP/voltage/frequency byte. Read them freely; do not write them.
- Never write a byte that has no IFR question describing it.
- Some options exist twice: a Gigabyte front-end copy in `Setup` and the AMD CBS copy in
  `AmdSetup` (e.g. Global C-state Control: Setup 0x13D and AmdSetup 0x06). Report both values;
  if they disagree after a write, say so, because the firmware may resync one from the other.
- Memory-related CBS options are consumed by the PSP/ABL from the APCB before UEFI variables
  exist. A changed AmdSetup byte alone may not take effect; verify after the boot instead of
  assuming (e.g. `numactl -H`), and if it did not apply, the option has to be set in the setup UI.
- A bad value that prevents POST is recovered by a CMOS clear, which also resets everything to
  defaults (Above 4G Decoding becomes Disabled, XMP off). Say this before a risky write.
- Conditional options (`SuppressIf`/`GrayOutIf` in the dump) may be ignored by the firmware
  when their condition is not met; mention it.

## Known map (F3d, verified against the live variables 2026-11-24)

| Setting | VarStore | Offset | Values |
|---|---|---|---|
| Initial Display Output | Setup | 0x34 (32-bit LE) | 0x40030100 PCIe 1 Slot, 0x40010300 PCIe 2, 0x02040000 PCIe 3, 0x00030100 PCIe 4, 0x00010300 PCIe 5 (value looks like bus/dev/fn of the slot's root port; RTX 3070 is behind 00:01.3) |
| Global C-state Control (Gigabyte page) | Setup | 0x13D | 0 Disabled, 1 Enabled, 3 Auto |
| Extreme Memory Profile | Setup | 0x142 | 0 Disabled, 1 Profile1, 2 Profile2 |
| PCIe Slot Configuration | Setup | 0x336 | 0 Auto, 1 Gen1, 2 Gen2, 3 Gen3 |
| CSM Support | Setup | 0x33C | 0 Disabled, 1 Enabled |
| Video OPROM | Setup | 0x345 | 0 Disabled, 1 UEFI Only, 2 Legacy Only |
| Other PCI Device ROM Priority | Setup | 0x346 | 0 Disabled, 1 UEFI Only, 2 Legacy Only |
| Above 4G Decoding | Setup | 0x37A | 0 Disabled, 1 Enabled |
| Re-Size BAR Support | Setup | 0x37B | 0 Disabled, 1 Auto |
| ASPM Support | Setup | 0x388 | 0 Disabled, 1 Force L0s, 55 Auto |
| Global C-state Control (CBS) | AmdSetup | 0x06 | 0 Disabled, 1 Enabled, 3 Auto |
| Memory interleaving | AmdSetup | 0x8D | 0 None, 1 Channel, 2 Die, 3 Socket, 7 Auto |
| Memory Clock Speed | AmdSetup | 0x98 | value x 33.33 MHz (45 = 1500 MHz = DDR4-3000), 255 Auto |
| Force PCIe gen speed | AmdSetup | 0xFA | 1 Gen1, 3 Gen3, 15 Auto (hidden unless Combo CBS at 0x00 is 9) |
| SB Clock Spread Spectrum (Chipset tab) | Setup | 0xAD | 0 Disabled, 1 Enabled (default) |
| SB Clock Spread Spectrum Option (debug menu) | Setup | 0xB9 | 0 -0.362%, 1 -0.375% (default) ... 5 -0.475% |
| IOMMU (Chipset tab) | Setup | 0x3B2 | 0 Disabled, 1 Enabled, 15 Auto |
| PCIe Slot1/3/5/7 bifurcation | AMD_PBS_SETUP | 0x1A-0x1D | 0 full width, see dump |

Not present in F3d: PSPP Policy, Early Link Speed, APBDIS, Fixed SOC P-State, "CPU PCIe Spread Spectrum".

Full write-up of the 2026-11-24 session and the current state: `~/local-ai/bios-x399-f3d/README.md`.

Results after the 2026-11-24 reboot (which bytes the firmware honours):

- `Setup` 0x34 Initial Display Output = PCIe 5 Slot: **applied** (boot VGA moved from MI50 <pci-48> to the RTX 3070).
- `AmdSetup` 0x8D Memory interleaving = Channel: byte kept, **no effect** (still 1 NUMA node). Needs the setup UI.
- `AmdSetup` 0x06 Global C-state Control = Disabled: byte kept, effect unconfirmed (Linux still lists C2;
  `Setup` 0x13D still Auto).
- So: `Setup` bytes work from Linux; treat `AmdSetup` (CBS) bytes as not applied until verified after the boot.

## Re-extracting after a BIOS update

Download the new image into a new empty directory, then (paths as arguments, `python3 -I`):
`tools/uefiextract <image> unpack`, copy the `Section_PE32_image_*_{Setup,CbsSetupDxe,AmdPbsSetupDxe}_body.bin`
files to `*.efi`, run `tools/ifrextractor <file>.efi verbose` on each, and check the VarStore
sizes against the live variables before trusting any offset. Gigabyte's site blocks scripted
fetches; the real download URL is in the archived support page on web.archive.org.
