# UPDATE 28c correction

MEASURED hs40 700..1000: 27.00 -> 26.77 ms, net 230 us/token. Only five (L20..36), not eight, sites exceed 512 rows here. Even prorating 464*5/8=290 us, the net was 21% short. Replace that extrapolation by 46 us per active site at this length. Not a measurement on the eight-site forecast range.

MEASURED median L24..36 prefix in t40/{s40,s40q}/layers.tsv steps 700..999: ~655 -> 538 us; old dense 121.1 -> paired TP 80.9 us. Saving is localized (~117/site, including ~40 in queue and projections), but other layers and the head were slower on the second run. Do not book the whole local gain. DERIVED use 230/(5*117) ~0.39 net/local sensitivity for the next projection split; no additional reduction of transform time assumed. Require paired runs and identical logits.
