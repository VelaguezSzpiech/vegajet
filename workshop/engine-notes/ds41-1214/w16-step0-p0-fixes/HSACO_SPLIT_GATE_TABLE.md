| toolchain | object | .text B | kernels | max VGPR | spills v/s | scratch B | lds_dword | s_bfe_i64 | buffer_wbinvl1 | scratch insn | vj_hsaco_gate | row |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| rocm641 | vj_mla_kv_ring.hsaco | 6936 | 3 | 46 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_mla_olora_mt1.hsaco | 11472 | 1 | 54 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_mla_olora_mt2.hsaco | 11956 | 1 | 56 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_mla_olora_mt4.hsaco | 12748 | 1 | 60 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_mla_olora_mt8.hsaco | 14300 | 1 | 62 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_router_r1k3.hsaco | 6628 | 1 | 20 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_router_r1k6.hsaco | 15736 | 1 | 34 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_router_r2k3.hsaco | 8052 | 1 | 23 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_router_r2k6.hsaco | 17700 | 1 | 35 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_router_r3k3.hsaco | 9408 | 1 | 26 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_router_r3k6.hsaco | 19428 | 1 | 34 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_router_r4k3.hsaco | 10624 | 1 | 28 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_router_r4k6.hsaco | 20984 | 1 | 34 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_router_r5k3.hsaco | 11896 | 1 | 30 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_router_r5k6.hsaco | 22732 | 1 | 36 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_router_r6k3.hsaco | 13008 | 1 | 34 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| rocm641 | vj_router_r6k6.hsaco | 24036 | 1 | 39 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_mla_kv_ring.hsaco | 6692 | 3 | 47 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_mla_olora_mt1.hsaco | 10856 | 1 | 55 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_mla_olora_mt2.hsaco | 11316 | 1 | 57 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_mla_olora_mt4.hsaco | 12092 | 1 | 61 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_mla_olora_mt8.hsaco | 13644 | 1 | 63 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_router_r1k3.hsaco | 6524 | 1 | 20 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_router_r1k6.hsaco | 12884 | 1 | 28 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_router_r2k3.hsaco | 7948 | 1 | 23 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_router_r2k6.hsaco | 14852 | 1 | 29 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_router_r3k3.hsaco | 9232 | 1 | 26 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_router_r3k6.hsaco | 16484 | 1 | 31 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_router_r4k3.hsaco | 10520 | 1 | 28 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_router_r4k6.hsaco | 18100 | 1 | 33 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_router_r5k3.hsaco | 11772 | 1 | 31 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_router_r5k6.hsaco | 19724 | 1 | 36 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_router_r6k3.hsaco | 12960 | 1 | 34 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |
| therock | vj_router_r6k6.hsaco | 21224 | 1 | 39 | 0/0 | 0 | 0 | 0 | 0 | 0 | PASS | PASS |

OBJECTS: 34, FAIL: 0  -> PASS
max .text over all objects: 24036
