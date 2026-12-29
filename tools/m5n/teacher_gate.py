# SPDX-License-Identifier: AGPL-3.0-only
"""Compare all 640 teacher-forced predictions including the complete 262K vocabulary.

Run from the private directory holding truth.i32 and the *-teacher*.f32 traces.
Apply the 1e-4 absolute-error test to individual projection captures separately.
Promotion also requires three correct retrievals in each of the ten contexts.
"""
import argparse
import os

import numpy as np


def trace(path):
    dtype = np.dtype([("lane", "<i4"), ("step", "<i4"), ("scores", "<f4", (262144,))])
    if os.stat(path).st_size != 640 * dtype.itemsize:
        raise ValueError(f"{path} has the wrong number of predictions")
    data = np.memmap(path, dtype=dtype, mode="r")
    lanes, steps = data["lane"], data["step"]
    keys = 64 * lanes + steps
    if (steps < 0).any() or (steps >= 64).any() or (lanes < 0).any() or (lanes >= 10).any() or not np.array_equal(
        np.sort(keys), np.arange(640)
    ):
        raise ValueError(f"{path} has missing, extra or duplicate positions")
    return data["scores"], keys.argsort()


def compare(ref, test, truth):
    a, left = ref
    b, right = test
    total, peak, hits, max_diff = 0.0, 0.0, 0, 0.0
    for pos in range(0, 640, 8):
        batch = slice(pos, pos + 8)
        x, y = a[left[batch]], b[right[batch]]
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("nonfinite logit in trace")
        top = x.argmax(axis=1)
        if not np.array_equal(top, truth[batch]):
            raise ValueError("teacher tokens differ from reference predictions")
        hits += int(np.count_nonzero(top == y.argmax(axis=1)))
        if np.array_equal(x, y):
            continue
        x, y = x.astype(np.float64), y.astype(np.float64)
        max_diff = max(max_diff, float(np.abs(x - y).max()))
        for vals in (x, y):
            vals -= vals.max(axis=1, keepdims=True)
            vals -= np.log(np.exp(vals).sum(axis=1, keepdims=True))
        kl = np.sum(np.exp(x) * (x - y), axis=1)
        total += float(kl.sum())
        peak = max(peak, float(kl.max()))
    return hits, total / 640, peak, max_diff


def passes_teacher(hits, mean, *, turbo=False):
    if not (0 <= hits <= 640 and np.isfinite(mean)):
        return False
    return (hits >= 615 and mean <= 0.015) if turbo else (hits >= 634 and mean < 0.005)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate", nargs="+")
    parser.add_argument("--tokens", default="truth.i32")
    parser.add_argument("--turbo", action="store_true",
                        help="use 615/640 and mean KL <= 0.015 for experimental Turbo traces")
    args = parser.parse_args()
    truth = np.fromfile(args.tokens, "<i4")
    if len(truth) != 640:
        parser.error("expected ten 64-token reference answers")
    a = trace(args.reference)
    failed = False
    for path in args.candidate:
        hits, mean, peak, diff = compare(a, trace(path), truth)
        good = passes_teacher(hits, mean, turbo=args.turbo)
        print(path, f"top1={hits}/640 mean_KL={mean:.9g} peak_KL={peak:.9g} max_abs={diff:.9g}",
              "PASS" if good else "FAIL", flush=True)
        failed |= not good
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
