# gpuq-batch
Loads the model once and runs waiting tests of the same model after one another. Usage: `gpuq-batch --help`.
- No broker change. Each test queues in gpuq itself; the first granted one runs the batch (at most 10 minutes) and served tests leave the queue.
- Opt-in per test: only programs that know `VJ_HOLDER_SOCK`. Engine side: `ds41-iq1m/clload/work/HOLDER-API.md`.
- Weights changed, holder gone, or no `HOLDER ATTACHED` line: that test's result is dropped and it runs alone.
- Tests: `python3 -B test_batch.py` (stand-in queue, holder and program). `test_live.py` goes through the CPU fixture broker (`BATCHQ_GPUQ` = a client that adds `--fixture`). Neither uses card time.
- Files while running: `/run/user/UID/gpuq-batch/` (`lead.log` stays).
