## Original goals and later promotion gates

MEASURED unless labeled DERIVED. Speeds are per chat in prose / code / edit order. A miss remains a miss after a phase closes.

| Goal | Result | Measurement and remaining limit |
|---|---|---|
| One chat at 1M, 220 / 300 / 400 minimum | Missed | Fast Q8 180.4 / 217.6 / 283.4. The verifier takes 8.40–9.49 ms per round. Prose needs 1.99 tokens per round at that cost and delivered 1.64. |
| Two chats at 1M, 190 / 240 / 300 minimum | Missed | Fast Turbo 149.4 / 188.5 / 214.0. Code needs 2.81 tokens per round and delivered 2.21. |
| Two-chat slowest within 3% | Mixed | DERIVED 0.5%, 5.7% and 3.4% below the median at 1M. Different accepted draft lengths affect the tail. |
| Four chats at 250K, 160 / 200 / 240 minimum | Missed | Fast Max 124.6 / 144.2 / 167.4. Edits need 3.57 tokens per round and delivered 2.49. |
| Context cost at most 5% | Missed | DERIVED +8.30% to +13.78% for Q8 over the four measured widths from 8K to 1M. The grouped scorer reduced the scan cost but selection and long-prefix reads still grow. |
| Track 1 Q8 M1 / M4 / M8 at most 5.95 / 8.0 / 9.8 ms | Missed | 6.649 / 8.835 / 10.762 ms at 8K. Dense work and expert verification still dominate. |
| 1×1M, 2×1M, 4×250K and one growth to 512K | Passed | Installed Q8 21/21 required facts plus 3/3 after 524,160 prompt tokens with 128 reserved. One shared document, private requests. |
| 180 ms cached read at 250K | Mixed | Installed Q8 Pi turn medians 990.0 and 105.2 ms. Slowest 2,301.7 and 385.2 ms. The latter turn already had a resident prefix. A host restore or longer changed suffix costs more. |
| Fast target quality and answer replay | Passed against frozen target | Q8 640/640 KL 0, Turbo 632/640 KL 0.003078. Max 623/640 KL 0.008914 under the separate 0.012 gate. All private fact copies passed. Exact indexing differs from the frozen index. |
| Fast Concise | Opt-in | Scale zero byte-identical. DERIVED 43.1% lower completion time for 15 complete pairs, 5 unmatched caps. Active overhead missed 1% at M4, M8 and M12. |
| Ten-slot replacements | Withheld | Q8 and Turbo passed quality but lost aggregate throughput. Max 90.18 tok/s/chat at ten, below 100. At 250K several capped baseline requests prevent a paired Concise comparison. |
| MTP training | Dropped | One trained head, one A/B/A load. Best ten-chat change was −0.29% on prose. The one-chat control on the ten-slot engine also failed raw replay. The 5% gate failed. |
| Isolation, hardware and safety | Limits respected | 175 W, 1,140 MHz, at most 28.444 GiB/card in the five tracks. No UE/DE. No observed timed decode pauses. The installed Q8 growth read needed cooling and a later stale monitor heartbeat stopped that server. The transient recovery is recorded separately. |
