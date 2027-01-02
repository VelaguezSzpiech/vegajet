# W92 — W88 tree verify rebase

Base: `ead8ab7570b8cf3bab8444f1b542f80d1b1a4b79` in isolated `src/`. `git apply -3` merged W88 cleanly. The ordered added and removed lines match W88 exactly; only patch context and metadata changed.

Deliverables: `lane.patch` (SHA-256 `c8c4c04b8eb712174535db243a36243871e9f7f5c5709f1962ee8caaae745dc9`) and four copied gfx906 objects in `hsaco/`. Fresh offline builds matched all four byte for byte.

## Offline verification

- `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check "$WORK/lane.patch"` and isolated `git diff --cached --check`: passed.
- `clang++ -fsyntax-only` on all 10 changed C++ translation units: no errors (`syntax.log`). CPU-only CMake build of the test targets succeeded.
- Five CPU tests passed (`tests.log`, `parity.log`): verify tree, tree host, DSpark Ultra V3, Engram tree plan and DSpark tree mock E2E. The latter compared TREE=0, TREE=1 and the oracle: 150 bit-identical tokens. All 18 tested linear HSACOs matched pristine ead8ab7 byte for byte (`identity.log`).
- `tools/vj_strict_gate.py --max-vgpr 40`: 4/4 objects, 12/12 kernels passed, zero scratch and BFE64 (`gate.log`). All 12 exported kernel names (`symbols.txt`) occur exactly once in `ops/kernels/hsaco_gates.txt`. The select kernel uses 19,488 B LDS; it passes the requested gate but not an extra 12 KiB LDS cap.
- Privacy audit passed (`privacy.log`). No GPU access or hardware parity testing. The shared repository was not modified.
