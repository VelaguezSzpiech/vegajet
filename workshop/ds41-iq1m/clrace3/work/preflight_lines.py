# Whole --spec command without cards (long_m12k, 2026-12-25 19:10: arm 44 lacked a kernel on card 2 after 40 s of work): every arm, one to six rows, all cards.
if "--spec" in a and not bad:
    import subprocess
    if b"VJ_SPEC_DRY" not in open(a[i], "rb").read(): bad.append(f"{a[i]} cannot check its arms without cards: merge clrace3 (VJ_SPEC_DRY) and rebuild")
    else:
        e = {k: v for k, v in os.environ.items() if k != "VJ_ALLOW_GPU"}; e["VJ_SPEC_DRY"] = "1"
        r = subprocess.run(a, env=e, capture_output=True, text=True, timeout=120)
        if r.returncode or "SPEC ARMS: plain and" not in r.stderr:
            bad += [l[:220] for l in r.stderr.splitlines() if re.match(r"SPEC ARMS|KERNEL FILES|refused|.*Refused", l)][-10:] or [f"dry run of the --spec command failed, rc={r.returncode}"]
