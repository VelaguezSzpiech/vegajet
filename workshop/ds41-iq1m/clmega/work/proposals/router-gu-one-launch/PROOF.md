# Card 1: router and shared gate/up in one launch; task list written by the host into card memory (proposal, prototype only)
**Independent:** router and shared gate/up only read y (after its copy) and write different buffers. One queue never overlaps launches, so they run one after the other: 10.4 + 14.2 us.
**Prototype:** rgu/rgu.hip holds both existing kernels as inline functions, router groups first. Simulator, real weights of layer 7: 7.96 + 12.47 -> 15.30 us, PASS real=1 bitEq=1 (logits, published logits, gate/up, flag, counter). Scaled to the measured launches: 18.4 us.
**Task list:** 120 copy launches of 3.7 us per step (7,168 bytes each) read host memory. The host can write the used entries through the mapped card memory, as it does for launch arguments; the flush before the doorbell exists already.
**Step, dag.py:** router part -136 us at 1,200, -128 at 16; copy part -147 / -146; both -268 / -255.
**Weak point:** the logits must be visible about 12 us after the start (10.4 now). At 15 us the router part is only -47, at the end of the launch +87. The simulator does not give this time; measure it first.
**Host cost** of writing the entries (at most 1 KB per card at one row) is not in the number.
**Refuted if:** see p.json.
