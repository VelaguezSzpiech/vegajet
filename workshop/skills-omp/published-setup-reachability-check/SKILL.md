---
name: published-setup-reachability-check
description: "Decide whether a published multi-GPU throughput claim (tensor split, P2P all-reduce, 69 t/s etc.) can be reproduced on this 2x MI50 box: check split mode, BAR, KFD peer links and the split-mode roofline, treat the project's own docs as authority over pasted notes, and MEASURE before rejecting tensor mode."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Is a published multi-GPU speed claim reachable on this box?

Use before copying a setup that claims high tokens/s on 2x MI50. Costs no GPU window for the checks,
and prevents two opposite errors: chasing an unreachable mechanism, or rejecting a reachable one.

## 1. Split mode is the first question, not the kernel

Read what the published command actually asks for:

- `-sm tensor` / TP2 / "all-reduce" / "push partials into the peer card's VRAM" => peer-mapped fast
  path is what the author had. **Absence of peer access does NOT make tensor split useless** — see §4.
- `-sm layer` => no peer access needed, but the cost is structural: layer split **serialises** the
  cards for one token (card 0's layers, then card 1's), so the roofline is
  `weights / one_card_bandwidth`, not the aggregate.

Do the arithmetic before believing either number:

```
layer roofline  = weights / (one card BW)      # 17.6 GB / 1024 GB/s ~= 17 ms/pass  ~= 58 t/s
tensor roofline = weights / (sum of card BW)   # 17.6 GB / 2048 GB/s ~=  8.6 ms/pass ~= 116 t/s
```
60-70 % of the relevant roofline is normal. Measured on this box for a dense 27B Q4: layer **40.5 t/s**
(~70 % of the layer roofline), tensor **56.66 t/s** (~49 % of the tensor roofline) — so tensor wins here
even with no peer mapping, by ~40 %.

## 2. Read the facts from the driver (§ is evidence, not a verdict)

```bash
for d in <pci-45> <pci-48>; do sudo lspci -s $d -vv | grep -E 'Region 0|LnkSta'; done   # BAR size, link width
ls /sys/bus/pci/devices/<pci-45>/ | grep resource0_resize                       # resizable BAR?
python3 - <<'PY'   # KFD topology: is there a GPU<->GPU link at all?
import glob, os
def props(p):
    t = open(p).read().split(); return {t[i]: t[i+1] for i in range(0, len(t)-1, 2)}
for n in sorted(glob.glob('/sys/class/kfd/kfd/topology/nodes/*')):
    pr = props(f'{n}/properties')
    if pr.get('simd_count', '0') == '0': continue          # CPU node
    print(n, 'gpu simd', pr.get('simd_count'))
    for l in sorted(glob.glob(f'{n}/io_links/*')):
        print('   io_link', props(f'{l}/properties'))
    print('   p2p_links', len(glob.glob(f'{n}/p2p_links/*')))
PY
```

Measured here 2026-11-16: each GPU has exactly one io_link, **PCIE to the CPU node, 0 p2p_links**;
`Region 0 [size=16G]` (half the 32 GB VRAM), no `resource0_resize`. Consequently
`hipDeviceCanAccessPeer`=0 both ways, `hipDeviceEnablePeerAccess` returns **rc=0 while mapping nothing**
(false positive — only a real peer write proves access: it faults `Page not present or supervisor
privilege`), and both ACS clearing and `iommu=pt` changed nothing. No kernel parameter creates a link.

## 3. Authority order for the configuration

A pasted rundown is a claim; the project's repo is evidence. For castagna-veloce,
`docs/models/<model>.md` and `docs/BENCHMARKS.md` are in the tree and give the real serve line and the
real numbers (702 prefill / 43.9 plain / 69.5 with MTP, all TP2). Check the paste against them: a
`-b 4096` or `--spec-draft-n-max 1` that contradicts the repo is a transcription error, not a finding.

## 4. Verdict shapes — and the trap in "no peer access"

- **Reachable as published**: same split mode, published number within ~60-80 % of the same roofline.
  Reproduce faithfully (`skill://castagna-faithful-reproduction`).
- **Reachable, degraded**: the mechanism exists only as a fallback (e.g. host-staged all-reduce instead
  of peer writes). This is the normal case on a platform without peer mapping: **it costs ~18 %, not
  100 %** — measured 56.66 vs the author's 69.5 on the same model. Say which fallback was in play when
  reporting the number.
- **Not reachable**: the split mode itself fails or is unusably slow **in the unmodified build**. Only
  then is the finding "[quote removed]", and a platform/firmware change is the user's decision.

**Never conclude "tensor split is dead here" from one number.** On this box a 1.35 t/s reading was
traced to a locally patched profile (`GGML_CUDA_VIRTUAL_PER_GPU=1` + `LLAMA_TP_GROUP=2` + candidate
patches); the unmodified upstream build reaches 56.66 t/s in the same mode. One factor per arm, and
record the profile with the number.

## 5. Cheap gates to run first anyway

- `gpuq check --loads N --max-sec S --caps W` before queueing: 150 W is a <=180 s burst, so a long
  two-arm run at 150 W is refused — split it into one arm per window rather than overriding a safeguard.
- Model files: verify quant, size and layer count by parsing the GGUF header (`block_count`,
  `head_count`, `head_count_kv`, `key_length`, `value_length`) instead of assuming; geometry decides KV
  cost per token and therefore how much depth hurts.
- Record the power cap actually in effect and refuse only asymmetry or a mid-run change; never write a
  shared-host cap to make a run fit.
