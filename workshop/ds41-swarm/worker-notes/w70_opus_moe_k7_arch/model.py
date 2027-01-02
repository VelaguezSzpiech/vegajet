#!/usr/bin/env python3
"""Byte census, occupancy and latency-overlap projection for raw_k7 (MI50 gfx906). Pure arithmetic, no device access.
Every input is either a launch/stride constant from repo/core (cited) or an explicitly labelled ASSUMPTION."""
dim, inter, slots_routed = 5120, 768, 6
nb_gu, nb_dn = dim // 32, inter // 32
q3_gu = dim // 32 * 12 + dim // 64 * 4          # vm_engine.cpp:8586 -> 2240
w4_gu = dim // 2 + dim // 32 * 2                 # 2880
q3_dn = inter // 32 * 14                          # vm_engine.cpp:8589 -> 336
w4_dn = inter // 32 * 18                          # 432
gu = slots_routed * inter * 2 * q3_gu + inter * 2 * w4_gu
dn = slots_routed * dim * q3_dn + dim * w4_dn
print(f"strides: gu Q3 {q3_gu} B/row, W4 {w4_gu}; down Q3 {q3_dn}, W4 {w4_dn}")
print(f"GU   bytes/layer {gu/1e6:.2f} MB  (x40 = {40*gu/1e6:.0f} MB/tok)")
print(f"down bytes/layer {dn/1e6:.2f} MB  (x40 = {40*dn/1e6:.0f} MB/tok)")
q2_gu = slots_routed * inter * 2 * 1600 + inter * 2 * w4_gu
print(f"(the 767 MB/tok premise equals the Q2 stride 1600: {40*q2_gu/1e6:.0f} MB/tok)")
peak = 715e9
for name, b, live, card0 in (("raw_gu", gu, 45.5e-6, 40e-6), ("raw_down", dn, 38.8e-6, 28.1e-6)):
    print(f"{name}: floor {b/peak*1e6:5.1f} us @715 | live {live*1e6:.1f} us = {b/live/1e9:4.0f} GB/s ({b/live/peak:.0%})"
          f" | Card-0 {card0*1e6:.1f} us = {b/card0/1e9:4.0f} GB/s ({b/card0/peak:.0%})")
# occupancy (gfx906: 4 SIMD x 10 wave slots, 256 VGPR/lane/SIMD, 64 KiB LDS/CU, LDS alloc granule 512 B)
def occ(vgpr, lds, threads=512, grid=None):
    waves = threads // 64
    by_vgpr = (256 // (-(-vgpr // 4) * 4)) * 4 // waves
    by_lds = 65536 // (-(-lds // 512) * 512) if lds else 99
    by_slots = 40 // waves
    wg = min(by_vgpr, by_lds, by_slots)
    return wg, by_vgpr, by_lds, by_slots, (grid / 60 if grid else None)
for name, v, l, g in (("raw_gu", 40, 7808, 168), ("raw_down", 40, 13304, 180), ("raw_down@LDS10880", 40, 10880, 180)):
    wg, bv, bl, bs, per = occ(v, l, grid=g)
    print(f"{name}: WGs/CU = min(VGPR {bv}, LDS {bl}, wave slots {bs}) = {wg} (= {wg*8} waves/CU); grid supplies {per:.1f} WGs/CU")
# ---- latency-overlap projection (ASSUMPTIONS, not measurements) ----
T_L2, T_HBM = 0.6e-6, 1.2e-6   # ASSUMPTION: loaded L2-hit / first HBM access latency on MI50 at 1725 MHz
gu_base = 3 * T_L2 + T_HBM            # 3 serialized x loads, barrier, then first weight round trip
gu_new = max(T_L2, T_HBM)             # x loads and stripe-0 weights in flight together, barrier drains both
dn_base = 5 * T_L2                    # ids, post, comb, eaq codes, eas/easum: five serialized round trips
dn_new = 1 * T_L2
ep_save = 0.75 * T_L2 + 0.25 * T_HBM  # hc rows fetched before publish_and_wait instead of after the flags
dp_save = 2 * T_L2                    # opt-in direct push: no partial store-drain + reload on the last arrival
g = gu_base - gu_new; d = dn_base - dn_new + ep_save
print(f"projection: GU prologue -{g*1e6:.1f} us, down prologue+epilogue -{d*1e6:.1f} us "
      f"=> -{40*(g+d)*1e3:.2f} ms/tok (default) ; direct-push variant additional -{40*dp_save*1e3:.2f} ms/tok")
print(f"speed-of-light: if both kernels hit 715 GB/s with zero ramp/epilogue/AR cost, live saving would be "
      f"{40*((45.5e-6 - gu/peak) + (38.8e-6 - dn/peak))*1e3:.2f} ms/tok")
