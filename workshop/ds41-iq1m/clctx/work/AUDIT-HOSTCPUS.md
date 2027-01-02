# Audit of 32d6f026 (iq1m/host-cpus, tools/iq_host_cpus.hpp). 26 Dec, CPU only

- Only our own threads: READ, it walks /proc/self/task and calls sched_setaffinity on those numbers only. No file of the system is written.
- Only narrower: READ, the new set is always the given one without the interrupt's processor and its twin. A thread with a set of its own keeps it and is counted in the line.
- Nothing found, not readable, not in the set, or fewer than 8 left: the given set stays and the line says why. READ, and TESTED by their 57 checks (own compile).
- Threads started later take the set of the thread that starts them. All present ones are set in two rounds. A thread that pins itself later (offload/host.cpp) would escape; that code is not used by --spec and --chat (READ).
- look(): in empty_target(), before the clock of the pass, and before every chat message ("not part of any time"). If the interrupt moves DURING a pass, this pass stays unprotected; the next one is right.
- Loop helpers. start() comes after the weights are loaded, so loading time does not change (READ). With taskset 18 -> 16, without taskset (look.sh) 24 -> 22.
  Bits: READ, the parallel loops of this path write separate rows or blocks and have no floating-point sum over threads; the only reduction is a logical "and". The number of helpers cannot change a number. The tile code and the output copy name their own counts (4 and 6), so they are not touched.
- VJ_HOST_CPUS=all: no thread is set and the helpers stay; one line more in the log. Any other value is refused before the cards.

P1, P2: none. P3: (a) the pass during which the interrupt moves; the reader of the card check catches it. (b) 0 late waits alone do not prove the repair: in look1m the text pn1m had none either.

VERDICT: PASS for the card check.
