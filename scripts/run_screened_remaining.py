"""Run the handoff runner group by group (resumable, failure-isolated).

For every selected manifest group a one-row manifest is written and the unmodified
handoff runner is invoked with --source-manifest/--group-set. Completed groups
(report.json with one record) are skipped; failures are logged with the group id
to errors.jsonl and processing continues.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True, help="screened_eval_handoff package root")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--group-set", choices=("pilot", "remaining", "all"), default="remaining")
    args = ap.parse_args()
    pkg, out = args.package.resolve(), args.out.resolve()
    manifest = pkg / "run_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    is_pilot = lambda r: r["is_pilot"].strip().lower() in ("true", "1", "yes")
    chosen = [r for r in rows if args.group_set == "all" or (is_pilot(r) == (args.group_set == "pilot"))]
    groups_dir = out / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)
    errors = out / "errors.jsonl"
    done = failed = skipped = 0
    for row in chosen:
        group = row["group_key_v2"]
        gdir = groups_dir / group.replace(":", "_")
        report = gdir / "report.json"
        if report.is_file():
            try:
                if len(json.loads(report.read_text(encoding="utf-8"))["records"]) == 1:
                    skipped += 1
                    continue
            except Exception:
                pass
        gdir.mkdir(parents=True, exist_ok=True)
        single = gdir / "_single_manifest.csv"
        mrow = dict(row)
        mrow["midi_file"] = str((pkg / row["midi_file"]).resolve())
        with single.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerow(mrow)
        cmd = [sys.executable, str(pkg / "code" / "scripts" / "run_screened_eval.py"),
               "--source-manifest", str(single),
               "--group-set", "pilot" if is_pilot(row) else "remaining",
               "--audit", str(pkg / "data" / "checkpoint_membership_audit.json"),
               "--splits", str(pkg / "data" / "unified-v1.splits.v2.parquet"),
               "--models", str(pkg / "models"), "--out", str(gdir)]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        (gdir / "run.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
        if proc.returncode == 0 and report.is_file():
            done += 1
            print(f"OK   {group} {time.time()-t0:.1f}s", flush=True)
        else:
            failed += 1
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-8:]
            with errors.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"group_key": group, "returncode": proc.returncode,
                                    "error_tail": tail}, ensure_ascii=False) + "\n")
            print(f"FAIL {group}: {tail[-1] if tail else ''}", flush=True)
    print(json.dumps({"selected": len(chosen), "done_now": done, "skipped_complete": skipped, "failed": failed}))


if __name__ == "__main__":
    main()
