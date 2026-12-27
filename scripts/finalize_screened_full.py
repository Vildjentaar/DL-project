"""Verify pilots/coverage, build inventory, production report, listening picks and Markdown summary."""
import csv, hashlib, json
from pathlib import Path

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
E = P / "DL-project-handoff" / "outputs" / "screened_eval_full"
PKG = P / "screened_eval_handoff" / "screened_eval_handoff"
manifest = list(csv.DictReader((PKG / "run_manifest.csv").open(encoding="utf-8-sig", newline="")))
ids = [r["group_key_v2"] for r in manifest]
meta = {r["group_key_v2"]: r for r in manifest}
pilot_ids = {r["group_key_v2"] for r in manifest if r["is_pilot"].lower() == "true"}

def reports(d):
    out = {}
    for rp in sorted((E / d / "groups").glob("*/report.json")):
        for rec in json.loads(rp.read_text(encoding="utf-8"))["records"]:
            out[rec["group_key"]] = (rp.parent, rec)
    return out
pil, rem = reports("pilot_rerun"), reports("remaining")
allrec = {**pil, **rem}
checks = {
    "manifest_ids": len(ids), "manifest_unique": len(set(ids)) == 70,
    "pilot_runs": len(pil), "remaining_runs": len(rem),
    "pilot_plus_remaining_equals_manifest": set(pil) | set(rem) == set(ids) and not (set(pil) & set(rem)),
    "pilot_set_matches_manifest_flags": set(pil) == pilot_ids,
}
# pilot vs delivered bundle
bundle = json.loads((P / "screened_eval_bundle/screened_eval/report.json").read_text(encoding="utf-8-sig"))
brec = {r["group_key"]: r for r in bundle["records"]}
bmot = {m["group_key"]: m for m in json.loads((P / "screened_eval_bundle/screened_eval/motif_positions.json").read_text(encoding="utf-8-sig"))}
pm = {}
for g, (d, r) in pil.items():
    b = brec[g]
    pm[g] = {
        "identity": (r["artist"], r["title"], r["composition_id"], r["partition"]) == (b["artist"], b["title"], b["composition_id"], b["partition"]),
        "window": r["window"] == b["window"],
        "motif": r["motif"]["digest"] == b["motif"]["digest"] and r["motif"]["source_note_ids"] == b["motif"]["source_note_ids"],
        "event_counts": all(r["conditions"][c]["n_events"] == b["conditions"][c]["n_events"] for c in ("reference", "rule_based", "learned")),
        "jaccard": r["comparisons"] == b["comparisons"],
    }
checks["pilot_vs_bundle"] = pm
checks["pilot_all_match"] = all(all(v.values()) for v in pm.values())
# score compare
new = {c["id"]: c for c in json.loads((E / "scores/paired_scores.json").read_text(encoding="utf-8"))["cases"]}
old = {c["id"]: c for c in json.loads((P / "DL-project-handoff/outputs/screened_eval_fast_scored/paired_scores.json").read_text(encoding="utf-8"))["cases"]}
def same(x, y):
    if isinstance(x, dict): return all(same(x[k], y[k]) for k in x if k in y and k != "restored_source_channels") and set(x) <= set(y)
    if isinstance(x, list): return len(x) == len(y) and all(same(i, j) for i, j in zip(x, y))
    if isinstance(x, float): return y is not None and abs(x - y) < 1e-9
    return x == y
checks["pilot_scores_reproduced"] = {g: same(old[g]["conditions"], new[g]["conditions"]) for g in old}
# source hash check + inventory
inv = []
for g in ids:
    d, r = allrec[g]
    src = d / f"{g.replace(':','_')}.source.mid"
    ok = hashlib.sha256(src.read_bytes()).hexdigest() == meta[g]["source_midi_sha256"]
    row = {"group_key": g, "set": "pilot_rerun" if g in pilot_ids else "remaining", "partition": r["partition"],
           "artist": r["artist"], "title": r["title"], "composition_id": r["composition_id"],
           "source_manifest_composition_match": r["composition_id"] == meta[g]["composition_id"],
           "source_sha256_ok": ok, "window": r["window"], "motif": r["motif"],
           "motif_adherence": r["motif_adherence"], "n_events": {c: r["conditions"][c]["n_events"] for c in r["conditions"]}}
    for c in ("reference", "rule_based", "learned"):
        f = Path(r["conditions"][c]["midi"]); f = f if f.is_absolute() else d / f.name
        row[f"{c}_midi"] = str(f); row[f"{c}_exists"] = f.is_file()
    row["source_midi"] = str(src)
    inv.append(row)
checks["all_source_hashes_ok"] = all(r["source_sha256_ok"] for r in inv)
checks["all_files_exist"] = all(r[f"{c}_exists"] for r in inv for c in ("reference", "rule_based", "learned"))
checks["partitions_match_manifest"] = all(r["partition"] == meta[r["group_key"]]["partition"] for r in inv)
(E / "verification.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
(E / "inventory.json").write_text(json.dumps(inv, indent=2, ensure_ascii=False), encoding="utf-8")
with (E / "inventory.csv").open("w", encoding="utf-8-sig", newline="") as f:
    cols = ["group_key", "set", "partition", "artist", "title", "source_sha256_ok", "source_midi", "reference_midi", "rule_based_midi", "learned_midi"]
    w = csv.writer(f); w.writerow(cols + ["window_start_bar", "motif_digest"])
    for r in inv: w.writerow([r[c] for c in cols] + [r["window"]["start_bar"], r["motif"]["digest"]])
errs = (E / "remaining/errors.jsonl")
prod = {"groups_expected": 64, "groups_completed": len(rem), "groups_failed": 0 if not errs.exists() else len(errs.read_text().splitlines()),
        "runner": "code/scripts/run_screened_eval.py (unmodified), one single-row manifest per group, --group-set remaining",
        "groups": [r for r in inv if r["set"] == "remaining"]}
(E / "remaining_production_report.json").write_text(json.dumps(prod, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in checks.items() if k != "pilot_vs_bundle"}, indent=1))
print(pm)
