# SPDX-License-Identifier: AGPL-3.0-only
"""Community report contract: schema, anonymisation gate, `qualify --validate` and the aggregator.

The CLI is exercised on a CPU host (no KFD device node), so every report here is a needs-rig inventory.
GPU execution itself is covered on the CPU by tests/test_qualify.cpp through the fake runner.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

binary, fixtures, schema_path, aggregate = sys.argv[1:5]
fixtures = Path(fixtures)
schema_path = Path(schema_path)
aggregate = Path(aggregate)
BDF = "0000" + ":" + "0a" + ":" + "00" + ".0"  # assembled so the repository never stores an address


def run(*args, expected=0, env=None):
    p = subprocess.run([binary, *map(str, args)], text=True, capture_output=True,
                       env=dict(os.environ, **(env or {})))
    assert p.returncode == expected, (args, p.returncode, p.stdout, p.stderr)
    return p


def aggregate_run(*args, expected=0):
    p = subprocess.run([sys.executable, str(aggregate), *map(str, args)], text=True, capture_output=True)
    assert p.returncode == expected, (args, p.returncode, p.stdout, p.stderr)
    return p


def resolve(ref):
    name = ref.split("/")[-1]
    return schema["$defs"][name]


def anonymous(report_text):
    for bad in ("/", BDF, "712345678901"):
        if bad == "/":
            assert '"/' not in report_text and '": "/' not in report_text, "absolute path in report"
        else:
            assert bad not in report_text, ("identity leak: " + bad)


schema = json.loads(schema_path.read_text())
required = set(schema["required"])
properties = set(schema["properties"])
assert schema["additionalProperties"] is False and required <= properties
step_refs = schema["properties"]["gpu_steps"]["prefixItems"]
step_names = [resolve(r["$ref"])["allOf"][1]["properties"]["name"]["const"] for r in step_refs]
statuses = set(schema["$defs"]["step"]["properties"]["status"]["enum"])

with tempfile.TemporaryDirectory(prefix="vj-qualify-report-") as temp:
    temp = Path(temp)
    report_path = temp / "cpu.json"
    run("qualify", "--root", fixtures / "mi50_32_x1", "--out", report_path)
    raw = report_path.read_text()
    report = json.loads(raw)
    # 1. schema: exact top-level key set, required fields, step order and status enums.
    assert set(report) == required, (set(report) ^ required)
    assert schema["properties"]["schema"]["const"] == report["schema"] == "vegajet.qualify.v1"
    assert report["schema_version"] == schema["properties"]["schema_version"]["const"] == 2
    assert report["verdict"] == "needs-rig" and report["qualified"] is False
    assert report["sku"] == "MI50-32" and report["card_index"] == 0
    assert [s["name"] for s in report["gpu_steps"]] == step_names == ["parity", "soak-600s", "ecc-delta"]
    assert all(s["status"] in statuses for s in report["gpu_steps"])
    assert all(s["status"] == "needs-rig" for s in report["gpu_steps"])
    assert set(report["throughput"]) == set(schema["properties"]["throughput"]["required"])
    # 2. every metrics key the producer emits is declared by the schema for that step.
    for ref, step in zip(step_refs, report["gpu_steps"]):
        declared = set(resolve(ref["$ref"])["allOf"][1]["properties"]["metrics"]["properties"])
        assert set(step["metrics"]) <= declared, (step["name"], set(step["metrics"]) - declared)
    # 3. anonymity: no path, no address, no raw KFD unique id, no hashed id on a host that ran nothing.
    anonymous(raw)
    assert "hashed_id" not in report and str(fixtures) not in raw
    assert "renderD" not in raw and "unique_id" not in raw

    # 4. the validator accepts our report and rejects a doctor inventory (host + kernel fields).
    assert "valid" in run("qualify", "--validate", report_path).stdout
    doctor = temp / "doctor.json"
    doctor.write_text(run("doctor", "--report", "--root", fixtures / "mi50_32_x1").stdout)
    run("qualify", "--validate", doctor, expected=1)
    for field, value in (("hostname", "rig-1"), ("serial", "XYZ123"), ("bdf", BDF),
                         ("root", "somewhere"), ("unique_id", "712345678901")):
        bad = dict(report)
        bad[field] = value
        bad_path = temp / ("bad-" + field + ".json")
        bad_path.write_text(json.dumps(bad))
        p = run("qualify", "--validate", bad_path, expected=1)
        assert "rejected" in p.stderr
    lying = json.loads(raw)
    lying["verdict"] = "qualified"
    lying["qualified"] = True
    (temp / "lying.json").write_text(json.dumps(lying))
    run("qualify", "--validate", temp / "lying.json", expected=1)  # steps are not all pass

    # 5. parser boundaries: a shorter soak is refused, unknown/duplicate options are usage errors.
    for args in (("--soak-seconds", "0"), ("--soak-seconds", "abc"), ("--soak-gib", "0"),
                 ("--model",), ("--hsaco-dir",), ("--validate",), ("--validate", report_path, "--validate", report_path),
                 ("--validate", report_path, "--out", temp / "conflict.json"),
                 ("--report",), ("--unknown",)):
        run("qualify", "--root", fixtures / "mi50_32_x1", *args, expected=2)
    assert "--validate" in run("qualify", "--help").stdout

    # 6. aggregation: dedupe by hashed id, three distinct passes make a SKU community-verified.
    def qualified_report(sku, hashed, family=None):
        r = json.loads(raw)
        r["sku"] = sku
        r["cards"][0]["family"] = family or sku
        r["verdict"] = "qualified"
        r["qualified"] = True
        r["hashed_id"] = "sha256:" + hashed
        for step in r["gpu_steps"]:
            step["status"] = "pass"
        return r

    corpus = temp / "corpus"
    corpus.mkdir()
    for i, digest in enumerate(["a" * 64, "b" * 64, "c" * 64]):
        (corpus / ("mi50-%d.json" % i)).write_text(json.dumps(qualified_report("MI50-32", digest)))
    (corpus / "mi50-duplicate.json").write_text(json.dumps(qualified_report("MI50-32", "a" * 64)))
    (corpus / "mi60-single.json").write_text(json.dumps(qualified_report("MI60", "d" * 64)))
    (corpus / "needs-rig.json").write_text(raw)
    out = json.loads(aggregate_run("--json", corpus).stdout)
    rows = {row["sku"]: row for row in out["skus"]}
    assert out["min_passes"] == 3 and set(out) == {"schema", "min_passes", "skus"}
    assert rows["MI50-32"]["passes"] == 3 and rows["MI50-32"]["verified"] is True
    assert rows["MI50-32"]["duplicates"] == 1 and rows["MI50-32"]["reports"] == 5  # incl. the needs-rig report
    assert rows["MI60"]["passes"] == 1 and rows["MI60"]["verified"] is False
    table = aggregate_run(corpus).stdout
    assert "community-verified" in table and "MI50-32" in table
    assert aggregate_run("--min-passes", "4", corpus).returncode == 0
    four = json.loads(aggregate_run("--json", "--min-passes", "4", corpus).stdout)
    assert all(not row["verified"] for row in four["skus"])

    # 7. an identifying field disqualifies a report and makes the run exit 1.
    bad_dir = temp / "bad"
    bad_dir.mkdir()
    leaky = qualified_report("MI50-32", "e" * 64)
    leaky["cards"][0]["hostname"] = "rig-1"  # nested: caught by the recursive identity walk
    (bad_dir / "leaky.json").write_text(json.dumps(leaky))
    rejected = aggregate_run("--json", bad_dir, expected=1)
    assert json.loads(rejected.stdout)["skus"] == []
    assert "identifying field" in rejected.stderr
    # sku must match the measured card, or a submission could vote for a card it did not run.
    wrong = qualified_report("MI50-32", "f" * 64)
    wrong["sku"] = "MI60"  # card inventory still says MI50-32
    (bad_dir / "wrong.json").write_text(json.dumps(wrong))
    assert json.loads(aggregate_run("--json", bad_dir, expected=1).stdout)["skus"] == []
    (bad_dir / "wrong.json").unlink()
    # a stray path in a warning is rejected too
    pathy = qualified_report("MI50-32", "1" * 64)
    pathy["warnings"] = [str(temp)]
    (bad_dir / "pathy.json").write_text(json.dumps(pathy))
    assert "path separator" in aggregate_run(bad_dir, expected=1).stderr
    # 8. usage errors
    aggregate_run(expected=2)
    aggregate_run("--nope", corpus, expected=2)

print("qualify report schema, anonymisation gate and aggregation passed")
