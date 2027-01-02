---
name: gfx906-rocblas-tensile-sidload
description: "Fix \"Cannot read TensileLibrary.dat ... for GPU arch : gfx906\" on ROCm 6.4.1 + MI50 by side-loading a version-matched gfx906 Tensile table, with no system ROCm change"
---

# gfx906 rocBLAS Tensile side-load

Use when a HIP program on this box (ROCm 6.4.1, MI50/gfx906) dies with:

```
rocBLAS error: Cannot read /opt/rocm-6.4.1/lib/rocblas/library/TensileLibrary.dat:
  No such file or directory for GPU arch : gfx906
```

## Why it happens

ROCm 6.4.1 ships **zero** gfx906 Tensile files. MI50 was dropped from official ROCm support in 6.0, so
`ls /opt/rocm-6.4.1/lib/rocblas/library/ | grep -c gfx906` returns 0. The generic `TensileLibrary.dat` fallback
is absent too, so rocBLAS cannot service any GEMM on this card. llama.cpp survives because it links rocBLAS but
never routes these ops through it; programs that use hipBLAS/hipBLASLt (which descend into rocBLAS) do not.

## Fix: side-load a version-matched table

**Match the rocBLAS MAJOR version, not "newest that has gfx906".** Installed here is rocBLAS 4.4.0 (ROCm 6.4.1).

| source | rocBLAS | gfx906 files | result |
|---|---|---:|---|
| ROCm 6.3 | 4.3.0 | 156 | **works** |
| ROCm 5.7 | 3.1.0 | 156 | loads, then SIGSEGV (exit 139) — major format gap |

```bash
W=$MNT/ai-test/rocm63-tensile; mkdir -p "$W"; cd "$W"
curl -sSL -o r63.deb \
  https://repo.radeon.com/rocm/apt/6.3/pool/main/r/rocblas/rocblas_4.3.0.60300-39~22.04_amd64.deb
mkdir x && dpkg-deb -x r63.deb x          # extract only; nothing installed
L=$W/x/opt/rocm-6.3.0/lib/rocblas/library
T=$HOME/gfx906-tensile-63
mkdir -p "$T" && cp -f "$L"/*gfx906* "$T"/
```

Run the program with the override (process-scoped, `/opt` untouched):

```bash
ROCBLAS_TENSILE_LIBPATH=$HOME/gfx906-tensile-63 <program> ...
```

## Verify

- `find "$T" -name '*gfx906*' | wc -l` → 156.
- The program should get past its first GEMM. A usage error (exit 2) or real output means the BLAS barrier is gone;
exit 134 = still no table, exit 139 = wrong table version.

## Do not upgrade ROCm

ROCm 7.x has strictly less gfx906 support, and this box already proves it: `build-r72`/`build-rnew` need
`libamdhip64.so.7` / `librocblas.so.5` / `libhipblas.so.3`, none installed. Upgrading also breaks the working
`build-iq` llama-server, which is linked against `libamdhip64.so.6` / `librocblas.so.4` / `libhipblas.so.2`.

## Notes

- Keep the extracted package on `$MNT/ai-test` (test artifacts), not in `$HOME`.
- `dpkg-deb -x` on a 149 MB deb to the HDD takes ~110 s; don't mistake it for a hang.
- Some engines have their own BLAS escape hatch (e.g. `STRATA_DENSE_MMQ=1`), but it may not cover every call site —
the side-load is what actually clears this.
