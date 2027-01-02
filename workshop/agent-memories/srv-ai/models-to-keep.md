---
name: models-to-keep
description: User statement 2026-12-24 on which local models stay (DeepSeek IQ1_S, Mistral 5 Nano, Qwen4, Hy4.1 Flash) and that older ones can go
metadata:
  type: feedback
---
On 2026-12-24 the user said they only want the DeepSeek that is being worked on (IQ1_S), Mistral 5 Nano and Qwen4, plus the new Hy4.1 Flash; "[quote removed]".
**Why:** free storage from old and deprecated models.
**How to apply:** show the list with sizes and get an OK before a permanent deletion. Open question put to the user that evening: whether the pruned GIGA pack behind `vegajet-ds41` stays. Speech models and personal files were not mentioned by the user. See [[hy41-flash-engine]], [[ds41-drop-pruned]].
Later the same evening the user said Flint and the old Hy4 are not needed, and that nothing the DeepSeek work needs may be lost: ask the DeepSeek sessions first.
The SATA Engram copy $MNT/h/models-engram/deepseek-v4.1-flash-1214 STAYS: the original checkpoint on $MNT/e links to it, and the DeepSeek handoff session says the live GIGA engine checks at start that it exists.
2026-12-24 about 22:00, approved by the user: deleted Flint Q8 and Hy4 AD-IQ2 (850 EVO), mini13, twin2 (850 EVO), DeepSeek 1017 IQ2 and Coder (Hitachi), MTP overlay, dfly2-tmp, w12_verify_live. The Coder copy on the Seagate ($MNT/g) was started and stopped: the drive reported SATA link errors (ICRC ABRT on ata6), typical of cable or port. Do not write to it before that is fixed. Flint and Hy4 Q3_K on the Hitachi are still there.
