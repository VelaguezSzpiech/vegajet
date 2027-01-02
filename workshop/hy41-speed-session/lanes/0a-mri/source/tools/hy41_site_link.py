#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_site_link.py [LATENCY]   Link floor and end of a mixing site for k rows, us. Rates MEASURED (peer writes: 12.98 GB/s between the x16 cards, 6.85 with the x8 card 1), latency of a hop fitted to the
raw clocks of real20/21/22 (last cell of 2 x 16384 bytes seen 5.8 to 6.1 us after the first store on the x8 card, 4.0 to 4.4 between the x16 cards: 1.1 to 1.7 us), the rest from sites-real22.
today: every card sends its part of all columns to both others.   relay: card 1 sends each half of the columns to one x16 card only; cards 0 and 2 add up one half each (card order, same bits) and send the sum."""
import sys
ROW, X8, X16 = 13312, 6850., 12980.
L = float(sys.argv[1]) if len(sys.argv) > 1 else 1.4
SEND, OWN, HUB, SITES = 1.0, 5.0, 0.8, 80           # begin -> stores leave; own values ready; hub: a poll, two additions, check words; exchange sites of a pass
def out(shares, c): return (1 - shares[c]) + 2 * shares[c] if c != 1 or shares[1] else 1.0
def end(k, form, after):
    if form == 'today': seen = SEND + 2 * k * ROW / X8 + L
    else: seen = max(SEND + k * ROW / X8 + L + HUB + L, SEND + 1.5 * k * ROW / X16 + L + HUB + L)
    return max(seen, OWN) + after, seen
print(f'latency {L}: bytes per site, row and direction: x8 card {2*ROW} today, {ROW} relay; x16 cards {2*ROW} today, {3*ROW//2} relay')
print('k | link alone x8: today relay | x16: today relay | last line seen: today relay | site begin to end: today, relay, relay with the serial part on all waves | us per pass saved: relay, both')
for k in (1, 2, 3, 4):
    a, s = end(k, 'today', 4.07); b, r = end(k, 'relay', 4.07); d, _ = end(k, 'relay', 2.90)
    print(f'{k} | {2*k*ROW/X8:5.2f} {k*ROW/X8:5.2f} | {2*k*ROW/X16:5.2f} {1.5*k*ROW/X16:5.2f} | {s:5.2f} {r:5.2f} | {a:5.2f} {b:5.2f} {d:5.2f} | {SITES*(a-b):5.0f} {SITES*(a-d):5.0f} | link alone per pass {SITES*2*k*ROW/X8:5.0f} -> {SITES*k*ROW/X8:5.0f}')
