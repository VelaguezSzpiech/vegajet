# Activation lines of gate/up fetched ahead into L2

MEASURED (tl15): on the same jobs gate/up reaches 3.06 TMAC/s, Down 4.69 with a dearer format. Both issue one 16-byte scalar load per 4 products.
Difference: a Down job reads 49 KB of inputs with 20 groups, a gate job 328 KB with 3 (6 when gate and up run together), so most first touches go to HBM.
Documented (ROCm Compute Profiler, shader engine): the scalar cache has no hit-on-miss, a request for a line that is still on its way is sent again.
HYPOTHESIS: slow first touches plus repeated misses limit gate/up. pack1 (one line for all 16 tokens) did not help, which fits: it changes the lines, not where they come from.

Change: per 32 inputs one global_load_dword, each lane one 64-byte line (16 tokens x 2 lines), 64 inputs ahead, clamped to the row. Value dropped, no result depends on it.
Cost: 32 L2 requests per 512 vector FMAs, 3 VGPR (45 -> 48, same 5 waves; IQ1_S 54 -> 57, same 4 waves).
Ceiling: the arm where all jobs read the same inputs. If that arm is not faster the idea is dead whatever the other arm says.
Forecast: 12 % of 103.2 us per layer and six inputs = 12.5 us, 100 ms per 1,200 tokens (DERIVED); the history of look-ahead leaves 47 %.

## After the diagnosis (gucold1, MEASURED)
Same-inputs arm: Q1_0 K16 8,041.6 -> 6,695.9 us, IQ1_S 8,706.2 -> 7,579.9, IQ2_XS 9,200.5 -> 8,167.8, shared Q5_K 12,292.3 -> 10,981.0.
now_us corrected: 103.2 us was tl15 on the old kernels, with the jobs of 1, 2 and 4 rows (15 us) that the switch does not touch. Now per format, only jobs with 8 or 16 rows, tl15 time x old rate / gucold1 rate (DERIVED).
The booked saving is the CEILING of each part. A load ahead can only reach a share of it.
Limit of the evidence: the Q5_K arm was measured with a different matrix per job, the real shared expert reads one matrix for all jobs, so its ceiling is less certain. K8 is priced with the K16 percentage (measured: Q1_0 K8 -17 %, IQ1_S K8 only -7 %).

## One part per direction, weighted mix (after the coordinator's correction)
Gate/up, us per layer and six inputs, now -> ceiling: Q1_0 41.7 (-6.98), IQ1_S 26.1 (-3.19, its K8 at the measured 7 %), IQ2_XS 4.0 (-0.44), shared Q5_K 14.1 (-1.50). Sum 85.9 -> -12.1 = 14 %, not the 17 % of Q1_0 named under "ceiling".
Down: 252 ms per 1,200 tokens with 8 or 16 rows (tl15) = 31.5 us, measured ceiling 7 % (IQ1_S K16) = 2.2 us; the same flag, so it is part of the change and gets its own arm.
