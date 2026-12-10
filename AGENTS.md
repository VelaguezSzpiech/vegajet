# VegaJet repository guidance

- Use [`docs/kb/`](docs/kb/) for measured ceilings, experiment history, and known dead ends.
- Run optimization work through `tools/vj_loop.py` ([LOOP](docs/kb/LOOP.md)); grade changes with `tools/vj_judge.py --tier N`.
- Keep execution model-agnostic: derive decisions from metadata and descriptors, not model names.
- Do not hardcode machine paths or PCI addresses; `tools/privacy_audit.sh` enforces repository hygiene.
- Keep `.hsaco` changes within the manifest VGPR limits, below 24,576 bytes per kernel, and free of private/SGPR spills and LDS-direct dword loads.
- Stop and report environment or hardware blockers as soon as they are found.
