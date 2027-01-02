# text lengths in tokens; every rest 1 2 3 31 33 63 64 65 97 127 behind a full batch of 128 once early and once late. Two loads, card.sh allows 180 s each.
# A: early behind one batch (128 + rest); late 1152 + 31, 1792 + 1, 1792 + 97. B: late 1152 + 2 3 33 63 64 65 127. 1152 = nine batches: the ring of the window layers (1024) has turned.
ENDS_A=129,130,131,159,161,191,192,193,225,255,1183,1793,1889
ENDS_B=1154,1155,1185,1215,1216,1217,1279
