#!/usr/bin/env python3
"""Resumable, verifying downloader for deepseek-ai/DeepSeek-V4.1-Flash-1214.

Storage split (see the storage plan for this build):
  * every file except shards 47 and 48  -> $MNT/e/models-test/deepseek-v4.1-flash-1214/
  * shards 47 and 48 (the engram shards) -> $MNT/h/models-engram/deepseek-v4.1-flash-1214/
  * shards 47 and 48 are then symlinked from the $MNT/e directory so that all
    48 shards are visible in one directory.

Download order: metadata/config/tokenizer/encoding/inference files first, then
shards 00001..00046, then shards 00047..00048.

Backends, in order of preference:
  1. hf_transfer            (HF_HUB_ENABLE_HF_TRANSFER=1) when importable
  2. huggingface_hub        (hf_hub_download) when importable
  3. curl -C - -L           resumable, retrying, byte-size verified (default here)

Every file is verified against the exact size advertised by the Hugging Face
API (?blobs=true); no file is counted as done on a partial or short transfer.

The script is resumable: re-running it skips files whose on-disk size already
matches the manifest and resumes truncated files from their last byte.

Usage:
  ./download_ds41_1214.py                # download everything, then verify
  ./download_ds41_1214.py --metadata-only
  ./download_ds41_1214.py --verify-only  # no network, size-check + symlinks
  ./download_ds41_1214.py --summarize    # rewrite DOWNLOAD_SUMMARY.md only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

WORK = Path("/srv/dev-bulk/builds/vj-ds41-1214/w1-download")
DIR_E = Path("$MNT/e/models-test/deepseek-v4.1-flash-1214")
DIR_H = Path("$MNT/h/models-engram/deepseek-v4.1-flash-1214")

LOG_PATH = WORK / "download_progress.log"
STATE_PATH = WORK / "download_state.json"
MANIFEST_CACHE = WORK / "manifest.json"
SUMMARY_PATH = WORK / "DOWNLOAD_SUMMARY.md"

ENGRAM_SHARDS = {
    "model-00047-of-00048.safetensors",
    "model-00048-of-00048.safetensors",
}

# Shard downloads: 5 concurrent connections keeps the box responsive and sits
# inside the 4-6 connection budget. The WAN link here saturates well below
# that, so more connections would only add jitter.
SHARD_WORKERS = 5
META_WORKERS = 6
MAX_ATTEMPTS = 6

_NICE_PREFIX = ["nice", "-n", "10"]
_lock = threading.RLock()  # reentrant: log() is called from within locked blocks


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with _lock:
        print(line, flush=True)
        try:
            with LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError as exc:  # logging must never kill the download
            print(f"WARN: cannot write log: {exc}", flush=True)


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0:
            return f"{n:,.1f} {unit}"
        n /= 1024.0
    return f"{n:,.1f} PiB"


def gb(n: float) -> str:
    return f"{n / 1e9:,.2f} GB"


# --------------------------------------------------------------------------- #
# manifest
# --------------------------------------------------------------------------- #
@dataclass
class Entry:
    name: str
    size: int
    sha256: str | None = None
    attempts: int = 0
    status: str = "pending"  # pending | done | failed
    bytes_on_disk: int = 0
    seconds: float = 0.0

    @property
    def target_dir(self) -> Path:
        return DIR_H if self.name in ENGRAM_SHARDS else DIR_E

    @property
    def dest(self) -> Path:
        return self.target_dir / self.name

    @property
    def is_shard(self) -> bool:
        return self.name.endswith(".safetensors") and self.name.startswith("model-")

    @property
    def shard_no(self) -> int:
        return int(self.name.split("-")[1]) if self.is_shard else 0


def _http_json(url: str, tries: int = 6) -> dict:
    last: Exception | None = None
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ds41-downloader/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            log(f"manifest fetch attempt {attempt}/{tries} failed: {exc}")
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"cannot fetch {url}: {last}")


def _size_from_api(entry: dict) -> int:
    size = entry.get("size") or 0
    lfs = entry.get("lfs") or {}
    return int(size or lfs.get("size") or 0)


def fetch_manifest() -> tuple[str, list[Entry]]:
    """Return (revision, entries) from the HF API, with a local cache."""
    log(f"fetching manifest for {REPO_ID}")
    data = _http_json(f"https://huggingface.co/api/models/{REPO_ID}?blobs=true")
    revision = data.get("sha") or "main"

    entries: list[Entry] = []
    for sib in data.get("siblings", []):
        name = sib["rfilename"]
        size = _size_from_api(sib)
        if size <= 0:  # a few repos omit sizes for non-LFS files
            size = head_size(name, revision)
        lfs = (sib.get("lfs") or {}).get("oid")
        entries.append(Entry(name=name, size=size, sha256=lfs))

    if not entries:
        raise RuntimeError("Hugging Face API returned an empty file list")

    missing = [e.name for e in entries if e.size <= 0]
    if missing:
        raise RuntimeError(f"no size for {len(missing)} files, e.g. {missing[:3]}")

    entries.sort(key=lambda e: (e.is_shard, e.shard_no, e.name))
    total = sum(e.size for e in entries)
    log(f"manifest: {len(entries)} files, {human(total)} ({gb(total)}), revision {revision[:12]}")
    MANIFEST_CACHE.write_text(
        json.dumps(
            {"repo": REPO_ID, "revision": revision, "total_bytes": total,
             "files": [{"name": e.name, "size": e.size} for e in entries]},
            indent=2,
        ),
        encoding="utf-8",
    )
    return revision, entries


def head_size(name: str, revision: str) -> int:
    url = f"https://huggingface.co/{REPO_ID}/resolve/{revision}/{name}"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ds41-downloader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            for hdr in ("x-linked-size", "Content-Length"):
                val = resp.headers.get(hdr)
                if val and val.isdigit():
                    return int(val)
    except (urllib.error.URLError, TimeoutError) as exc:
        log(f"HEAD {name} failed: {exc}")
    return 0


# --------------------------------------------------------------------------- #
# backends
# --------------------------------------------------------------------------- #
def detect_backend() -> str:
    try:
        import hf_transfer  # noqa: F401
        import huggingface_hub  # noqa: F401

        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        log(f"backend: hf_transfer (huggingface_hub {huggingface_hub.__version__}), HF_HUB_ENABLE_HF_TRANSFER=1")
        return "hf_transfer"
    except ModuleNotFoundError:
        pass
    try:
        import huggingface_hub

        log(f"backend: huggingface_hub {huggingface_hub.__version__} (hf_transfer not installed)")
        return "hf_hub"
    except ModuleNotFoundError:
        pass
    if shutil.which("curl"):
        log("backend: curl -C - -L (neither huggingface_hub nor hf_transfer installed)")
        return "curl"
    raise RuntimeError("no usable backend: install huggingface_hub or curl")


def _hf_headers() -> list[str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return [f"Authorization: Bearer {token}"] if token else []


def download_hf_hub(entry: Entry, revision: str) -> int:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=entry.name,
        revision=revision,
        local_dir=str(entry.target_dir),
    )
    return os.path.getsize(path)


def download_curl(entry: Entry, revision: str) -> int:
    dest = entry.dest
    url = f"https://huggingface.co/{REPO_ID}/resolve/{revision}/{entry.name}"

    have = dest.stat().st_size if dest.exists() else 0
    if have > entry.size:
        # Longer than the manifest says: not resumable. Move aside, never delete.
        aside = dest.with_name(dest.name + f".wrongsize-{int(time.time())}")
        log(f"WARN {entry.name}: on-disk {human(have)} > expected {human(entry.size)}; moved to {aside.name}")
        os.replace(dest, aside)
        have = 0

    cmd = [
        *_NICE_PREFIX, "curl",
        "-L", "--fail", "--fail-early",
        "--retry", "5", "--retry-delay", "5", "--retry-all-errors",
        "--connect-timeout", "30",
        "--speed-limit", "2048", "--speed-time", "180",   # abort dead stalls
        "-C", "-",                                        # resume from last byte
        "-o", str(dest),
        "--user-agent", "ds41-downloader/1.0",
    ]
    for hdr in _hf_headers():
        cmd += ["-H", hdr]
    cmd.append(url)

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()
        raise RuntimeError(f"curl exit {proc.returncode}: {err[-1] if err else 'unknown error'}")
    return dest.stat().st_size if dest.exists() else 0


FREE_SPACE_MARGIN = 2 * 1024 ** 3  # keep 2 GiB headroom on the target fs


def free_bytes(path: Path) -> int:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def download_one(entry: Entry, revision: str, backend: str) -> None:
    # nested files (encoding/tests/..., assets/...) need their own parent dir
    entry.dest.parent.mkdir(parents=True, exist_ok=True)

    # Other workloads share these disks; refuse to start rather than fill a
    # filesystem and leave a half-written shard behind.
    have = entry.dest.stat().st_size if entry.dest.exists() else 0
    need = entry.size - have
    free = free_bytes(entry.target_dir)
    if need > 0 and free < need + FREE_SPACE_MARGIN:
        entry.status = "failed"
        entry.bytes_on_disk = have
        log(f"FAIL  {entry.name}: needs {human(need)} more on {entry.target_dir} "
            f"but only {human(free)} free (margin {human(FREE_SPACE_MARGIN)}); not starting")
        return

    # Already complete? Nothing to do (this is what makes the run resumable).
    if entry.dest.exists() and entry.dest.stat().st_size == entry.size:
        entry.bytes_on_disk = entry.size
        entry.status = "done"
        log(f"skip  {entry.name} already complete ({human(entry.size)})")
        return

    started = time.monotonic()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        entry.attempts = attempt
        try:
            got = download_hf_hub(entry, revision) if backend in ("hf_transfer", "hf_hub") \
                else download_curl(entry, revision)
        except Exception as exc:  # noqa: BLE001 - retry anything transient
            log(f"retry {entry.name} attempt {attempt}/{MAX_ATTEMPTS}: {exc}")
            time.sleep(min(5 * attempt, 60))
            continue

        entry.bytes_on_disk = got
        if got == entry.size:
            entry.status = "done"
            entry.seconds = time.monotonic() - started
            rate = entry.size / entry.seconds if entry.seconds else 0
            log(f"ok    {entry.name} {human(entry.size)} in {entry.seconds:.0f}s ({human(rate)}/s)"
                + (f" after {attempt} attempts" if attempt > 1 else ""))
            return

        log(f"retry {entry.name} attempt {attempt}/{MAX_ATTEMPTS}: "
            f"size {human(got)} != expected {human(entry.size)}")
        time.sleep(min(5 * attempt, 60))

    entry.status = "failed"
    entry.seconds = time.monotonic() - started
    log(f"FAIL  {entry.name} after {MAX_ATTEMPTS} attempts ({human(entry.bytes_on_disk)} of {human(entry.size)})")


# --------------------------------------------------------------------------- #
# state / summary
# --------------------------------------------------------------------------- #
def save_state(entries: list[Entry], revision: str, extra: dict | None = None) -> None:
    payload = {
        "repo": REPO_ID,
        "revision": revision,
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_bytes_expected": sum(e.size for e in entries),
        "files": [
            {
                "name": e.name,
                "size": e.size,
                "status": e.status,
                "attempts": e.attempts,
                "bytes_on_disk": e.bytes_on_disk,
                "seconds": round(e.seconds, 1),
                "target": str(e.target_dir),
            }
            for e in entries
        ],
    }
    if extra:
        payload.update(extra)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_PATH)


def disk_usage(path: Path, entries: list[Entry]) -> int:
    total = 0
    for e in entries:
        if e.target_dir == path and e.dest.exists():
            total += e.dest.stat().st_size
    return total


def du(path: Path) -> str:
    if not path.exists():
        return "missing"
    st = os.statvfs(path)
    return f"{human(st.f_bavail * st.f_frsize)} free"


def symlink_status() -> list[tuple[str, bool, str]]:
    out = []
    for name in sorted(ENGRAM_SHARDS):
        link = DIR_E / name
        src = DIR_H / name
        if not os.path.lexists(link):
            out.append((name, False, "missing"))
        elif not link.is_symlink():
            out.append((name, False, "present but not a symlink"))
        elif not link.exists():
            out.append((name, False, f"dangling -> {os.readlink(link)}"))
        elif not src.exists():
            out.append((name, False, "target missing"))
        else:
            ok = link.stat().st_size == src.stat().st_size
            out.append((name, ok, f"-> {os.readlink(link)}"))
    return out


def write_summary(entries: list[Entry], revision: str,
                  started: str, finished: str | None, backend: str) -> None:
    total_expected = sum(e.size for e in entries)
    done = [e for e in entries if e.status == "done" and e.dest.exists() and e.dest.stat().st_size == e.size]
    failed = [e for e in entries if e.status == "failed"]
    pending = [e for e in entries if e.status == "pending"]

    bytes_e = sum(e.size for e in done if e.target_dir == DIR_E)
    bytes_h = sum(e.size for e in done if e.target_dir == DIR_H)
    verified_bytes = sum(e.size for e in done)
    complete = len(done) == len(entries)

    links = symlink_status()
    links_ok = all(ok for _, ok, _ in links)

    retried = [e for e in entries if e.attempts > 1]

    L: list[str] = []
    L.append("# DOWNLOAD SUMMARY — deepseek-ai/DeepSeek-V4.1-Flash-1214\n")
    if complete and links_ok:
        L.append(f"**Status: COMPLETE** — all {len(entries)} files downloaded and byte-size verified.\n")
    else:
        L.append(f"**Status: IN PROGRESS** — {len(done)}/{len(entries)} files verified. "
                 "Re-run `download_ds41_1214.py` to resume; it skips completed files.\n")

    L.append(f"- Repository: `{REPO_ID}`")
    L.append(f"- Revision: `{revision}`")
    L.append(f"- Backend: `{backend}`")
    L.append(f"- Started: {started}")
    L.append(f"- Summary written: {finished or time.strftime('%Y-%m-%d %H:%M:%S')}")
    if retried:
        items = ", ".join(f"`{e.name}` (x{e.attempts})" for e in retried[:12])
        more = "" if len(retried) <= 12 else f" and {len(retried) - 12} more"
        L.append(f"- Files that needed retries: {len(retried)} — {items}{more}")
    else:
        L.append("- Files that needed retries: 0")

    L.append("\n## Totals\n")
    L.append("| Metric | Files | Bytes | Human |")
    L.append("|---|---:|---:|---|")
    L.append(f"| Expected (manifest) | {len(entries)} | {total_expected:,} | {gb(total_expected)} |")
    L.append(f"| Verified on disk | {len(done)} | {verified_bytes:,} | {gb(verified_bytes)} |")
    L.append(f"| of which on `$MNT/e` | {sum(1 for e in done if e.target_dir == DIR_E)} | {bytes_e:,} | {gb(bytes_e)} |")
    L.append(f"| of which on `$MNT/h` | {sum(1 for e in done if e.target_dir == DIR_H)} | {bytes_h:,} | {gb(bytes_h)} |")
    if pending:
        L.append(f"| Still pending | {len(pending)} | {sum(e.size for e in pending):,} | "
                 f"{gb(sum(e.size for e in pending))} |")
    if failed:
        L.append(f"| Failed | {len(failed)} | {sum(e.size for e in failed):,} | "
                 f"{gb(sum(e.size for e in failed))} |")

    L.append("\n## Targets\n")
    L.append(f"- `$MNT/e` dir: `{DIR_E}` — {disk_usage(DIR_E, entries):,} bytes present "
             f"({du(DIR_E)} on fs)")
    L.append(f"- `$MNT/h` dir: `{DIR_H}` — {disk_usage(DIR_H, entries):,} bytes present "
             f"({du(DIR_H)} on fs)")
    L.append(f"- Log: `{LOG_PATH}`")
    L.append(f"- State: `{STATE_PATH}`")

    L.append("\n## Symlinks (unified 48-shard view in $MNT/e)\n")
    L.append("| Link in `$MNT/e` | Resolves | Readable |")
    L.append("|---|---|---|")
    for name, ok, detail in links:
        L.append(f"| `{name}` | {'yes' if ok else 'NO'} | {detail} |")
    L.append(f"\nAll {len(links)} engram symlinks resolve: **{'yes' if links_ok else 'no'}**.")

    if retried:
        L.append("\n## Retries\n")
        for e in retried:
            L.append(f"- `{e.name}`: {e.attempts} attempts, {e.status}")
    else:
        L.append("\n## Retries\n\nNone. Every file transferred on the first attempt.")

    if not complete:
        L.append("\n## Remaining work\n")
        for e in (pending + failed)[:20]:
            L.append(f"- `{e.name}` — {human(e.size)} remaining -> `{e.target_dir}`")
        if len(pending) + len(failed) > 20:
            L.append(f"- ... and {len(pending) + len(failed) - 20} more "
                     f"({human(sum(x.size for x in (pending + failed)))} total)")

    SUMMARY_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"summary written to {SUMMARY_PATH} ({len(done)}/{len(entries)} verified)")


# --------------------------------------------------------------------------- #
# symlinks
# --------------------------------------------------------------------------- #
def ensure_symlinks() -> bool:
    ok = True
    for name in sorted(ENGRAM_SHARDS):
        link = DIR_E / name
        src = DIR_H / name
        if not src.exists():
            log(f"symlink {name}: target {src} missing, skipping")
            ok = False
            continue
        if os.path.islink(link):
            if link.exists() and link.stat().st_size == src.stat().st_size:
                log(f"symlink {name}: already correct -> {os.readlink(link)}")
                continue
            log(f"symlink {name}: replacing stale link -> {os.readlink(link)}")
            link.unlink()
        elif link.exists():
            log(f"symlink {name}: a real file is present at {link}; leaving it untouched")
            ok = False
            continue
        link.symlink_to(src)
        log(f"symlink {name}: created -> {src}")
    for name, good, detail in symlink_status():
        log(f"verify symlink {name}: {'OK' if good else 'PROBLEM'} {detail}")
        ok = ok and good
    return ok


# --------------------------------------------------------------------------- #
# preflight
# --------------------------------------------------------------------------- #
def preflight(entries: list[Entry]) -> None:
    need_e = sum(e.size for e in entries if e.target_dir == DIR_E)
    need_h = sum(e.size for e in entries if e.target_dir == DIR_H)
    for path, need in ((DIR_E, need_e), (DIR_H, need_h)):
        path.mkdir(parents=True, exist_ok=True)
        have = sum(e.dest.stat().st_size for e in entries
                   if e.target_dir == path and e.dest.exists())
        st = os.statvfs(path)
        free = st.f_bavail * st.f_frsize
        missing = need - have
        log(f"preflight {path}: need {human(need)} ({gb(need)}), present {human(have)}, "
            f"free {human(free)}")
        if free < missing:
            raise RuntimeError(
                f"not enough space on {path}: need {human(missing)} more, "
                f"only {human(free)} free"
            )
        if not os.access(path, os.W_OK):
            raise RuntimeError(f"{path} is not writable")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata-only", action="store_true", help="download only the non-shard files")
    ap.add_argument("--verify-only", action="store_true", help="no downloads; size-check and symlink")
    ap.add_argument("--summarize", action="store_true", help="only rewrite DOWNLOAD_SUMMARY.md")
    ap.add_argument("--shard-workers", type=int, default=SHARD_WORKERS)
    ap.add_argument("--meta-workers", type=int, default=META_WORKERS)
    args = ap.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    log("=" * 78)
    log(f"run start: {' '.join(sys.argv)}")

    if args.summarize and STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        entries = [Entry(name=f["name"], size=f["size"], status=f["status"],
                         attempts=f["attempts"], bytes_on_disk=f["bytes_on_disk"],
                         seconds=f["seconds"]) for f in state["files"]]
        write_summary(entries, state["revision"], state.get("started", "?"),
                      None, state.get("backend", "?"))
        return 0

    revision, entries = fetch_manifest()
    backend = detect_backend()

    if args.verify_only:
        for e in entries:
            e.bytes_on_disk = e.dest.stat().st_size if e.dest.exists() else 0
            e.status = "done" if e.bytes_on_disk == e.size else "pending"
        good = sum(1 for e in entries if e.status == "done")
        log(f"verify-only: {good}/{len(entries)} files match the manifest exactly")
        for e in entries:
            if e.status != "done":
                log(f"  mismatch {e.name}: {human(e.bytes_on_disk)} of {human(e.size)}")
        links_ok = ensure_symlinks() if good == len(entries) else False
        write_summary(entries, revision, "verify-only", None, backend)
        return 0 if good == len(entries) and links_ok else 1

    preflight(entries)
    started = time.strftime("%Y-%m-%d %H:%M:%S")

    meta = [e for e in entries if not e.is_shard]
    shards = [e for e in entries if e.is_shard]
    log(f"stage 1/3: {len(meta)} metadata files ({human(sum(e.size for e in meta))}) -> {DIR_E}")
    log(f"stage 2/3: {len(shards) - len(ENGRAM_SHARDS)} shards -> {DIR_E}; "
        f"{len(ENGRAM_SHARDS)} engram shards -> {DIR_H}")

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.meta_workers) as pool:
        list(pool.map(lambda e: download_one(e, revision, backend), meta))

    meta_ok = sum(1 for e in meta if e.status == "done")
    log(f"stage 1 done: {meta_ok}/{len(meta)} metadata files verified "
        f"in {time.monotonic() - t0:.0f}s")
    save_state(entries, revision, {"backend": backend, "started": started})

    if args.metadata_only:
        write_summary(entries, revision, started, None, backend)
        return 0 if meta_ok == len(meta) else 1

    shard_total = sum(e.size for e in shards)
    log(f"stage 2/3: starting {len(shards)} shards with {args.shard_workers} connections "
        f"({human(shard_total)} total)")

    def shards_on_disk() -> int:
        total = 0
        for e in shards:
            try:
                total += e.dest.stat().st_size
            except OSError:
                pass
        return total

    # The two 101 GB engram shards take hours each, so progress has to be
    # sampled from bytes on disk rather than from completed files.
    stop_heartbeat = threading.Event()

    def heartbeat() -> None:
        prev_t = time.monotonic()
        prev_b = shards_on_disk()
        while not stop_heartbeat.wait(120):
            now_b, now_t = shards_on_disk(), time.monotonic()
            rate = (now_b - prev_b) / max(now_t - prev_t, 1e-9)
            remaining = max(shard_total - now_b, 0)
            eta = remaining / rate / 3600 if rate > 0 else float("inf")
            complete = sum(1 for e in shards if e.status == "done")
            log(f"progress: {gb(now_b)} of {gb(shard_total)} shards "
                f"({100 * now_b / shard_total:.2f}%), {human(rate)}/s, "
                f"ETA {eta:.1f}h, files {complete}/{len(shards)}")
            save_state(entries, revision, {"backend": backend, "started": started})
            prev_t, prev_b = now_t, now_b

    t1 = time.monotonic()
    hb = threading.Thread(target=heartbeat, name="heartbeat", daemon=True)
    hb.start()
    try:
        with ThreadPoolExecutor(max_workers=args.shard_workers) as pool:
            list(pool.map(lambda e: download_one(e, revision, backend), shards))
    finally:
        stop_heartbeat.set()
        hb.join(timeout=5)

    shard_ok = sum(1 for e in shards if e.status == "done")
    log(f"stage 2 done: {shard_ok}/{len(shards)} shards verified "
        f"in {(time.monotonic() - t1) / 3600:.2f}h")

    log("stage 3/3: symlinks for the engram shards")
    links_ok = ensure_symlinks()

    failed = [e for e in entries if e.status != "done"]
    save_state(entries, revision, {"backend": backend, "started": started})
    write_summary(entries, revision, started, None, backend)

    if failed:
        log(f"INCOMPLETE: {len(failed)} files not verified: {[e.name for e in failed][:10]}")
        return 1
    if not links_ok:
        log("INCOMPLETE: symlink verification failed")
        return 1
    log(f"ALL {len(entries)} FILES COMPLETE AND VERIFIED")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("interrupted by user")
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001
        log(f"FATAL: {exc}")
        sys.exit(1)
