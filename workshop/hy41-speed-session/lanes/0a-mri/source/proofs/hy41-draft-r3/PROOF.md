# Three rows instead of seven, with the waiting switches
Causal block (dfly_attn_causal = true in the model's config; SGLang and vLLM refuse anything else): row m reads rows 0..m only, norms work per row. Drafts 1 to 3 need rows 0 to 2.
Bit-equal on the CPU at 1 and 2048 (realstep, hash of hidden rows and confidences). Forecast 3283 -> 2300 us short, 3966 -> 2800 us at 2048 (ESTIMATE). Floor 1075 us.
s4 is allowed because its fault is reproduced and gone: counters inside the reused area give exactly whole13's tokens, own counters give the reference.
