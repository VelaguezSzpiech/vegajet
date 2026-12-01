<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Synthetic GPU topology fixtures

These are invented KFD/DRM values for CPU parsing tests, not captured rig records
or qualification evidence. Numeric scalar files deliberately retain the sysfs
wire format; this directory license covers those values too. KFD properties
use decimal integers; DRM scalars use hexadecimal. All node and render indices
are synthetic. Node zero is a CPU; nodes 1, 2, 10 exercise numeric sorting.

Profile ID provenance: https://pci-ids.ucw.cz/read/PC/1002
Nominal specifications: AMD Radeon Instinct MI50/MI60 product briefs,
AMD Radeon VII and Radeon Pro VII specifications, AMD Instinct MI100 data sheet.
No silicon revision is a validated SKU discriminator: table revision -1 matches
any byte revision. Explicit KFD and DRM revisions must agree if both exist.
MI50 16/32 variants share an ID and differ by local VRAM. Shared 0x66a1 is
matched using CU count; Pro VII also requires AMD subsystem 0x081e.
Unknown combinations stay unknown. Reflashed boards cannot be authenticated
from sysfs; classification is inventory, not attestation.

Actual KFD VRAM bytes are preserved; up to 256 MiB below nominal is allowed for
reserved memory when selecting a profile, never more than nominal. Heap types
1/2 are local framebuffer, 0 is system memory; absent heap type is accepted for
older fixture/kernel formats. Nominal PCIe/XGMI/BAR/power values are not probes.

`unique_id` is present only on the MI50 32 GB tree: it exists solely so the
qualification report can prove a per-report salted hash never carries the raw
value. `mi50_32_x1` and `mi60_x1` carry synthetic `device/ras/*_err_count`
blocks (three and two) for the read-only RAS/ECC delta parser; `radeon_vii_x1`
has none, standing in for a card that exposes no ECC counters.

