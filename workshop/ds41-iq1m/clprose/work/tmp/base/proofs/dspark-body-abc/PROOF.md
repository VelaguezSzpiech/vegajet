# Iron Rule Proof: dspark-body-abc

Draft body bundle: body wq_a/wkv read FP8 pack bytes directly; attn_rp wave dot uses ds_swizzle
instead of ds_bpermute; wq_a+wkv and norm_q+kv_nr overlap (barrier=false); commit main_proj
mp2 split8 for n<=2 (mpk split4 otherwise) via VJ_DSPARK_MP_T. Cards: bundle-abc1 rc=0, exact
48/48 prose1+prose2. Draft cost per draft prose1 3181.0 -> 3070.7 (-110.3 us), prose2
3314.4 -> 3131.4 (-183.0 us), mean -146.5 us per draft step (6.5? per layer 3.6625 over 40
layers). CPU parity and pointer audit in work/cpu_bundle_abc_final.log, PASS 39567 checks.
Below the 200 us loop credit threshold; handed to accept for same-load A/B.
