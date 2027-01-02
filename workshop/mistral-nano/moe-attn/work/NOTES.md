# moe-attn notes (resume here after reboot)
## State (2026-12-22 ~00:30): kernels done, published in ../../INTERFACES.md, committed (branch m5n/moe-attn).
- ops/kernels/m5n/{vj_m5n_moe,vj_m5n_attn}.hip; tests tools/m5n/test_{moe,attn}.py (--backend emu|gpu).
- compile: sh work/cc.sh vj_m5n_moe|vj_m5n_attn ; metadata: python3 -I work/meta.py X.hsaco ; gate scripts work/gate/.
## Open
- Iron Rule: no `prove` (no NemoChonk baseline); compiler gate rejects both objects on LLVM's occupancy
  SGPR/VGPR padding (tool limitation). Not passed.
- Real-weight expert test once the GGUF download completes: test_moe.py --gguf FILE work/gg/vj_m5n_gguf LAYER RANK
- Perf: idx_select single workgroup (slow >40k ctx); attn_chunk LDS 29 KB limits 2 WG/CU; fuse z quant into moe_up.
