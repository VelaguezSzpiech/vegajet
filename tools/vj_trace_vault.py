#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Private, local backup of completed exports staged specifically for VegaJet (Linux)."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys


OUTBOX = "vegajet-trace-outbox"
VAULT = "vegajet-trace-vault-v1"
RESTORE = "vegajet-trace-restore"
MARK = ".vegajet-trace-role"
UUID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
ID = re.compile(r"[0-9a-f]{32}")
DIGEST = re.compile(r"[0-9a-f]{64}")
LANE = re.compile(r"[a-z][a-z0-9-]{0,31}")
DIR = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
BLOCK = 1024 * 1024
LOCAL = {"ext4", "xfs", "btrfs", "f2fs", "zfs", "overlay", "tmpfs"}


class Refused(Exception):
    """Fixed diagnostic only: filenames, content, identifiers and paths are private."""


def need(test, message):
    if not test:
        raise Refused(message)


def ownfd(stack, fd):
    stack.callback(os.close, fd)
    return fd


def private(st, directory=False):
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    need(kind(st.st_mode) and st.st_uid == os.geteuid() and not st.st_mode & 0o077
         and (directory or st.st_nlink == 1), "Expected an owner-only directory or regular single-link file.")


def canonical(value):
    need(isinstance(value, str) and value.startswith("/") and not value.startswith("//")
         and ".." not in Path(value).parts and str(Path(value)) == value and "\0" not in value,
         "Use an absolute, canonical local path (no placeholders or '..').")
    return Path(value)


def tree_path(stack, path):
    """Walk each component without following links; refuse any enclosing Git worktree."""
    fd = ownfd(stack, os.open("/", DIR))
    for part in ("", *path.parts[1:]):
        if part:
            fd = ownfd(stack, os.open(part, DIR, dir_fd=fd))
        need(not exists(fd, ".git") and not all(exists(fd, n) for n in ("HEAD", "objects", "refs")),
             "Private storage and configuration must be outside Git repositories.")
    return fd


def exists(parent, name):
    try:
        os.stat(name, dir_fd=parent, follow_symlinks=False)
        return True
    except FileNotFoundError:
        return False


def subdir(stack, parent, name, create=False):
    if create:
        try:
            os.mkdir(name, 0o700, dir_fd=parent)
            os.fsync(parent)
        except FileExistsError:
            pass
    fd = ownfd(stack, os.open(name, DIR, dir_fd=parent))
    st = os.fstat(fd)
    private(st, directory=True)
    need(st.st_dev == os.fstat(parent).st_dev, "Unexpected nested mount.")
    need(not exists(fd, ".git"), "Refusing a Git worktree.")
    return fd


def file_reader(stack, parent, name):
    fd = ownfd(stack, os.open(name, READ, dir_fd=parent))
    st = os.fstat(fd)
    private(st)
    need(st.st_dev == os.fstat(parent).st_dev, "Unexpected file mount.")
    return stack.enter_context(os.fdopen(fd, "rb", closefd=False))


def small(parent, name, limit=65536):
    with ExitStack() as stack:
        f = file_reader(stack, parent, name)
        data = f.read(limit + 1)
        need(len(data) <= limit, "Oversized configuration or receipt.")
        return data


def config(filename):
    path = canonical(filename)
    need(path.name == "vegajet-traces.local.json", "Use a dedicated vegajet-traces.local.json configuration.")
    with ExitStack() as stack:
        fd = tree_path(stack, path.parent)
        private(os.fstat(fd), directory=True)
        c = json.loads(small(fd, path.name))
    need(isinstance(c, dict) and set(c) == {"version", "outbox", "lanes", "primary", "backup", "reserve_mib"}
         and c["version"] == 1, "Invalid configuration schema.")
    outbox = canonical(c["outbox"])
    need(outbox.name == OUTBOX, "Use a dedicated vegajet-trace-outbox directory.")
    need(isinstance(c["lanes"], list) and 1 <= len(c["lanes"]) <= 64
         and all(isinstance(s, str) and LANE.fullmatch(s) for s in c["lanes"])
         and len(set(c["lanes"])) == len(c["lanes"]), "Invalid or duplicate harness lane.")
    need(type(c["reserve_mib"]) is int and c["reserve_mib"] >= 1, "Set a positive free-space reserve.")
    roots = [outbox]
    for role in ("primary", "backup"):
        v = c[role]
        need(isinstance(v, dict) and set(v) == {"mount", "uuid"} and isinstance(v["uuid"], str)
             and UUID.fullmatch(v["uuid"]), "Set the filesystem UUID for each volume.")
        roots.append(canonical(v["mount"]))
    need(c["primary"]["uuid"] != c["backup"]["uuid"], "Archive and backup require different filesystems.")
    for i, root in enumerate(roots):
        need(root != Path("/") and not any(p.startswith(".") for p in root.parts),
             "Use dedicated private locations, not system or application stores.")
        need(root != path and root not in path.parents, "Keep configuration separate from trace storage.")
        for other in roots[i + 1:]:
            need(root != other and root not in other.parents and other not in root.parents,
                 "Archive, backup and staging paths must be disjoint.")
    return c


def mounts():
    def unescape(s):
        return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), s)

    with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as f:
        for line in f:
            left, right = line.rstrip("\n").split(" - ", 1)
            fields = left.split()
            yield Path(unescape(fields[4])), unescape(fields[3]), right.split()[0], fields[2]


def local_only(path):
    match = [row for row in mounts() if row[0] == path or row[0] in path.parents]
    need(match and max(match, key=lambda row: len(row[0].parts))[2] in LOCAL,
         "Use local private storage, not a network or unknown filesystem.")


def live_volume(spec, fd):
    path = Path(spec["mount"])
    dev = os.fstat(fd).st_dev
    match = [row for row in mounts() if row[0] == path]
    need(len(match) == 1 and match[0][1] == "/" and match[0][2] in {"ext4", "xfs"}
         and match[0][3] == f"{os.major(dev)}:{os.minor(dev)}" and dev != os.stat("/").st_dev,
         "Expected a mounted, dedicated local ext4/XFS volume; no fallback to system disk.")
    device = os.stat(Path("/dev/disk/by-uuid") / spec["uuid"])
    need(stat.S_ISBLK(device.st_mode) and device.st_rdev == dev, "Wrong filesystem UUID at mount.")


def lock(fd):
    fcntl.flock(fd, fcntl.LOCK_EX)


def reserve(fd, floor, extra=0):
    space = os.fstatvfs(fd)
    need(space.f_bavail * space.f_frsize >= floor * BLOCK + extra,
         "Free-space reserve reached: preserve sources and add capacity; never prune.")


def unchanged(f):
    st = os.fstat(f.fileno())
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def stream(f, out=None):
    before = unchanged(f)
    h = hashlib.sha256()
    n = 0
    f.seek(0)
    while True:
        chunk = f.read(BLOCK)
        if not chunk:
            break
        h.update(chunk)
        n += len(chunk)
        if out is not None:
            out.write(chunk)
    need(unchanged(f) == before and n == before[2], "Export changed during read; retry the finished export.")
    return h.hexdigest(), n


def publish(parent, name, writer):
    """Publish a complete file without replacing a name. Interrupted writes have no name."""
    need(not exists(parent, name), "Destination already exists.")
    # Linux O_TMPFILE starts with zero links. The kernel drops it on interruption. linkat
    # follows only this process's known fd, never a path supplied by a trace or its producer.
    fd = os.open(".", os.O_TMPFILE | os.O_RDWR, 0o600, dir_fd=parent)
    with os.fdopen(fd, "wb") as out:
        writer(out)
        out.flush()
        os.fsync(fd)
        os.link(f"/proc/self/fd/{fd}", name, dst_dir_fd=parent, follow_symlinks=True)
    os.fsync(parent)


def enroll(parent, value, init):
    if exists(parent, MARK):
        need(small(parent, MARK) == value.encode(), "Unexpected private directory identity.")
    else:
        need(init and not os.listdir(parent), "Use an empty dedicated directory or the enrolled vault.")
        publish(parent, MARK, lambda out: out.write(value.encode()))


def vault(stack, c, role, init=False):
    mount = tree_path(stack, Path(c[role]["mount"]))
    live_volume(c[role], mount)
    root = subdir(stack, mount, VAULT, init)
    lock(root)
    enroll(root, "vj-trace-v1 " + role + " " + c[role]["uuid"] + "\n", init)
    objs = subdir(stack, root, "objects", init)
    records = subdir(stack, root, "receipts", init)
    return root, objs, records


def outbox(stack, c, init=False):
    p = Path(c["outbox"])
    local_only(p)
    root = tree_path(stack, p)
    private(os.fstat(root), directory=True)
    if init:
        lock(root)
    enroll(root, "vj-trace-v1 outbox\n", init)
    return root


def parse_receipt(raw):
    obj = json.loads(raw)
    need(isinstance(obj, dict) and set(obj) == {"v", "sha256", "bytes"} and obj["v"] == 1
         and isinstance(obj["sha256"], str) and DIGEST.fullmatch(obj["sha256"])
         and type(obj["bytes"]) is int and obj["bytes"] >= 0, "Invalid private receipt.")
    return obj["sha256"], obj["bytes"]


def read_checked(f, expected, out=None):
    need(stream(f, out) == expected, "Integrity mismatch: keep all originals and investigate.")


def install(store, lane, run, f, expected, floor):
    _, objects, receipts = store
    digest, n = expected
    receipt = lane + "." + run + ".json"
    if exists(receipts, receipt):
        need(parse_receipt(small(receipts, receipt)) == expected, "Run ID reused for different content.")
    if not exists(objects, digest):
        reserve(objects, floor, n + 4096)
        publish(objects, digest, lambda out: read_checked(f, expected, out))
    with ExitStack() as stack:
        read_checked(file_reader(stack, objects, digest), expected)
    # A retry may see a name installed just before an interrupted directory sync.
    os.fsync(objects)
    if not exists(receipts, receipt):
        reserve(receipts, floor, 4096)
        data = json.dumps({"v": 1, "sha256": digest, "bytes": n}, sort_keys=True).encode() + b"\n"
        publish(receipts, receipt, lambda out: out.write(data))
        return 1
    os.fsync(receipts)
    return 0


def records(store):
    for name in sorted(os.listdir(store[2])):
        m = re.fullmatch(r"([a-z][a-z0-9-]{0,31})\.([0-9a-f]{32})\.json", name)
        need(m, "Unexpected file in private receipt directory.")
        yield m[1], m[2], parse_receipt(small(store[2], name))


def inputs(stack, c, inbox):
    for lane in c["lanes"]:
        folder = subdir(stack, inbox, lane)
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".ready"):
                continue
            run = name[:-6]
            need(ID.fullmatch(run), "An export was marked ready without an opaque run ID.")
            yield folder, lane, run, name


def preflight(stack, c):
    """Check both volume identities, space, and the staging directory without writing."""
    p = Path(c["outbox"])
    local_only(p)
    root = tree_path(stack, p)
    private(os.fstat(root), directory=True)
    for role in ("primary", "backup"):
        fd = tree_path(stack, Path(c[role]["mount"]))
        live_volume(c[role], fd)
        reserve(fd, c["reserve_mib"])


def execute(args):
    c = config(args.config)
    floor = c["reserve_mib"]
    count = added = 0
    with ExitStack() as stack:
        if args.action in {"preflight", "init"}:
            preflight(stack, c)
            if args.action == "preflight":
                return {"mounts_and_outbox_checked": True}
        if args.action in {"init", "plan", "archive"}:
            init = args.action == "init"
            source = outbox(stack, c, init=init)
            primary = vault(stack, c, "primary", init=init)
            if args.action in {"init", "plan"}:
                backup = vault(stack, c, "backup", init=init)
                reserve(backup[0], floor)
            reserve(primary[0], floor)
            if init:
                for lane in c["lanes"]:
                    subdir(stack, source, lane, create=True)
                return {"initialized": True}
            if args.action == "archive" and (args.id or args.lane):
                need(args.lane in c["lanes"] and args.id and ID.fullmatch(args.id), "Specify a configured lane and opaque run ID.")
                work = [(subdir(stack, source, args.lane), args.lane, args.id, args.id + ".ready")]
            else:
                work = inputs(stack, c, source)
            for folder, lane, run, name in work:
                with ExitStack() as item:
                    f = file_reader(item, folder, name)
                    if args.action == "archive":
                        expected = stream(f)
                        added += install(primary, lane, run, f, expected, floor)
                    count += 1
            return {"ready": count} if args.action == "plan" else {"examined": count, "new_primary_receipts": added}
        if args.action == "finish":
            need(args.lane in c["lanes"] and ID.fullmatch(args.id), "Specify a configured lane and opaque run ID.")
            inbox = outbox(stack, c)
            folder = subdir(stack, inbox, args.lane)
            src = file_reader(stack, folder, args.id + ".ready")
            primary = vault(stack, c, "primary")
            expected = stream(src)
            install(primary, args.lane, args.id, src, expected, floor)
            # Finish the primary first even when the second drive is offline. Backup never
            # requires the original export once its primary receipt exists.
            try:
                backup = vault(stack, c, "backup")
                blob = file_reader(stack, primary[1], expected[0])
                install(backup, args.lane, args.id, blob, expected, floor)
            except (OSError, ValueError, Refused, TypeError, KeyError) as e:
                reason = str(e) if isinstance(e, Refused) else "check private configuration, mounts and storage"
                raise Refused("Primary verified; backup NOT verified: " + reason) from e
            return {"primary_receipt_verified": True, "backup_receipt_verified": True}
        if args.action == "backup":
            primary = vault(stack, c, "primary")
            backup = vault(stack, c, "backup")
            reserve(backup[0], floor)
            primary_runs = set()
            for lane, run, expected in records(primary):
                primary_runs.add((lane, run))
                with ExitStack() as item:
                    f = file_reader(item, primary[1], expected[0])
                    read_checked(f, expected)
                    added += install(backup, lane, run, f, expected, floor)
                    count += 1
            extra = sum((lane, run) not in primary_runs for lane, run, _ in records(backup))
            return {"primary_receipts_checked": count, "new_backup_receipts": added, "backup_only_receipts": extra}
        store = vault(stack, c, args.volume)
        if args.action == "verify":
            referenced = {}
            for _lane, _run, (digest, size) in records(store):
                need(referenced.setdefault(digest, size) == size, "Conflicting receipt sizes.")
                count += 1
            seen = set(os.listdir(store[1]))
            need(referenced.keys() <= seen, "A receipted object is missing.")
            for digest in seen:
                need(DIGEST.fullmatch(digest), "Unexpected file in private object directory.")
                with ExitStack() as item:
                    f = file_reader(item, store[1], digest)
                    read_checked(f, (digest, referenced.get(digest, os.fstat(f.fileno()).st_size)))
            return {"verified_receipts": count, "verified_objects": len(seen), "unreferenced_objects": len(seen - referenced.keys())}
        need(LANE.fullmatch(args.lane) and ID.fullmatch(args.id), "Invalid lane or run ID.")
        expected = parse_receipt(small(store[2], args.lane + "." + args.id + ".json"))
        p = canonical(args.to)
        need(p.name == RESTORE and not any(s.startswith(".") for s in p.parts),
             "Restore only to a dedicated vegajet-trace-restore directory.")
        for other in (Path(c["outbox"]), Path(c["primary"]["mount"]), Path(c["backup"]["mount"])):
            need(other != p and other not in p.parents and p not in other.parents, "Restore outside all trace roots.")
        local_only(p)
        dest = tree_path(stack, p)
        private(os.fstat(dest), directory=True)
        lock(dest)
        reserve(dest, floor, expected[1] + 4096)
        f = file_reader(stack, store[1], expected[0])
        publish(dest, args.lane + "." + args.id + ".restored", lambda out: read_checked(f, expected, out))
        return {"restored_and_verified": 1}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.environ.get("VEGAJET_TRACE_CONFIG"),
                        help="absolute path to an owner-only config outside Git, or VEGAJET_TRACE_CONFIG")
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("preflight", "init", "plan", "archive", "finish", "backup", "verify", "restore"):
        cmd = actions.add_parser(action)
        if action in ("archive", "finish"):
            cmd.add_argument("--lane", required=action == "finish")
            cmd.add_argument("--id", required=action == "finish")
        if action in ("verify", "restore"):
            cmd.add_argument("--volume", required=True, choices=["primary", "backup"])
        if action == "restore":
            for flag in ("lane", "id", "to"):
                cmd.add_argument("--" + flag, required=True)
    args = parser.parse_args(argv)
    try:
        need(args.config, "Not configured. Set VEGAJET_TRACE_CONFIG; no default path is searched.")
        result = execute(args)
    except Refused as e:
        print(f"trace vault: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        # Do not echo str(e): that discloses private paths, IDs and filenames.
        print(f"trace vault: filesystem operation failed (errno={e.errno}); sources preserved.", file=sys.stderr)
        return 1
    except (ValueError, KeyError, TypeError, UnicodeError):
        print("trace vault: invalid local configuration or receipt; sources preserved.", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
