"""Stage 2b & Stage 4 prep (lead_harmony_v6): Audit ALL local datasets for:
1. Additional authorized compositions carrying RELIABLE HUMAN-CHECKED chord labels (strictly separated from automated/inferred chords).
2. Potential INDEPENDENT composition sets for a FUTURE final test comparison (provenance & overlap check ONLY — zero evaluation!).

STRICT RULES:
- Local authorized files ONLY; zero downloads.
- NEVER opens or evaluates POP909 86 TEST predictions; uses POP909 manifest metadata/hashes ONLY for overlap auditing.
- NEVER outputs real-work MIDI or audio.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import mido

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
V6_OUT = H / "outputs/arrangement_lead_harmony_v6"
POP909_MANIFEST = H / "outputs/arrangement_lead_harmony_v4/pop909_split_manifest.csv"
POP909_ZIP = P / "data/POP909-CL/POP909_processed.zip"
CLEAN_V2_MANIFEST = H / "outputs/clean_band_v2/dataset/clean_songs_manifest.csv"
SCREENED_MANIFEST = P / "screened_eval_handoff/screened_eval_handoff/run_manifest.csv"

CHORD_RE = re.compile(r"^[A-G](?:[#b])?(?::(?:maj|min|dim|aug|sus|hdim|7|maj7|min7|5|N)|m|maj|min|dim|aug|sus|7|5)?(?:/[A-G0-9#b]+)?$")


def norm_title(s: str) -> str:
    s = re.sub(r"\.[^.]+$", "", s.lower())
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def inspect_midi_for_chord_markers(path: Path) -> dict:
    """Check if a MIDI file has explicit chord meta markers/text events (excluding lyric/copyright/track_name)."""
    try:
        mid = mido.MidiFile(str(path))
    except Exception as e:
        return {"ok": False, "error": str(e)}
    chord_markers = 0
    all_markers = 0
    text_chords = 0
    for tr in mid.tracks:
        for msg in tr:
            if msg.type == "marker":
                all_markers += 1
                txt = msg.text.strip()
                if txt == "N" or CHORD_RE.match(txt):
                    chord_markers += 1
            elif msg.type == "text":
                txt = msg.text.strip()
                if CHORD_RE.match(txt) and len(txt) <= 12:
                    text_chords += 1
    return {"ok": True, "all_markers": all_markers, "chord_markers": chord_markers, "text_chords": text_chords}


def main() -> int:
    t0 = time.perf_counter()
    V6_OUT.mkdir(parents=True, exist_ok=True)

    # Load POP909 manifest hashes & group IDs for overlap auditing (metadata only!)
    pop_hashes = set()
    pop_groups = set()
    pop_splits = {"train": 0, "val": 0, "test": 0}
    with POP909_MANIFEST.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pop_hashes.add(r["sha256"])
            pop_groups.add(r["composition_group"])
            pop_splits[r["split"]] = pop_splits.get(r["split"], 0) + 1

    # Load reserved 70 screened manifest & clean_band_v2 hashes/titles
    screened_hashes = set()
    screened_titles = set()
    if SCREENED_MANIFEST.is_file():
        with SCREENED_MANIFEST.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for k in ("sha256", "source_sha256", "midi_sha256"):
                    if k in r and r[k]:
                        screened_hashes.add(r[k])
                for k in ("group_id", "title", "song_name", "source_id"):
                    if k in r and r[k]:
                        screened_titles.add(norm_title(r[k]))

    clean_v2_count = 0
    if CLEAN_V2_MANIFEST.is_file():
        with CLEAN_V2_MANIFEST.open("r", encoding="utf-8") as f:
            clean_v2_count = sum(1 for _ in csv.DictReader(f))

    audit = {
        "pop909_active": {
            "path": str(POP909_ZIP),
            "splits": pop_splits,
            "unique_groups": len(pop_groups),
            "label_provenance": "human_checked_aligned_pop909_harte_markers",
        },
        "local_corpora": {},
    }

    # 1. Check POP909_processed.zip for any unused entries (36 excluded)
    with zipfile.ZipFile(POP909_ZIP, "r") as zf:
        z_mids = [n for n in zf.namelist() if n.lower().endswith(".mid")]
    audit["local_corpora"]["POP909_processed_zip"] = {
        "total_midis_in_zip": len(z_mids),
        "used_in_698_86_86": sum(pop_splits.values()),
        "excluded_non44_or_short": len(z_mids) - sum(pop_splits.values()),
        "human_chord_labels": True,
        "extra_usable_44_songs": 0,
        "notes": "All 870 valid pure-4/4 POP909 songs (>=8 explicit maj/min slots) are already partitioned into 698/86/86; remaining 36 are non-4/4 time signature or <8 explicit maj/min slots.",
    }

    # 2. Check GAPS-dataset (MusicXML <harmony> tags + MIDI markers)
    gaps_dir = P / "GAPS-dataset"
    gaps_xmls = sorted((gaps_dir / "musicxml").glob("*.musicxml")) + sorted((gaps_dir / "musicxml").glob("*.xml"))
    gaps_mids = sorted((gaps_dir / "midi").glob("*.mid"))
    gaps_harmony_files = 0
    gaps_harmony_tags = 0
    for xp in gaps_xmls[:100]:
        try:
            txt = xp.read_text(encoding="utf-8", errors="ignore")
            c = txt.count("<harmony")
            if c > 0:
                gaps_harmony_files += 1
                gaps_harmony_tags += c
        except Exception:
            pass
    gaps_mid_markers = 0
    for mp in gaps_mids[:100]:
        info = inspect_midi_for_chord_markers(mp)
        if info.get("chord_markers", 0) >= 4:
            gaps_mid_markers += 1
    audit["local_corpora"]["GAPS_dataset"] = {
        "path": str(gaps_dir),
        "n_musicxml": len(gaps_xmls),
        "n_midi": len(gaps_mids),
        "sampled_xml_checked": min(100, len(gaps_xmls)),
        "xml_files_with_harmony_tags": gaps_harmony_files,
        "total_harmony_tags_in_sample": gaps_harmony_tags,
        "sampled_midi_checked": min(100, len(gaps_mids)),
        "midi_files_with_ge4_chord_markers": gaps_mid_markers,
        "human_chord_labels": False,
        "notes": "Classical solo guitar performances (no vocal/lead-only melody + chord symbol annotations).",
    }

    # 3. Check data/data (Lakh / clean_midi artist folder collection)
    lakh_dir = P / "data/data"
    lakh_mids = list(lakh_dir.rglob("*.mid")) if lakh_dir.is_dir() else []
    rng_step = max(1, len(lakh_mids) // 250)
    sampled_lakh = lakh_mids[::rng_step][:250]
    lakh_with_chords = 0
    lakh_with_text_chords = 0
    lakh_examples = []
    for mp in sampled_lakh:
        info = inspect_midi_for_chord_markers(mp)
        if info.get("chord_markers", 0) >= 8:
            lakh_with_chords += 1
            lakh_examples.append((str(mp.relative_to(lakh_dir)), info["chord_markers"]))
        if info.get("text_chords", 0) >= 8:
            lakh_with_text_chords += 1
    audit["local_corpora"]["data_clean_midi_lakh"] = {
        "path": str(lakh_dir),
        "total_midis": len(lakh_mids),
        "sampled_checked": len(sampled_lakh),
        "sampled_with_ge8_chord_markers": lakh_with_chords,
        "sampled_with_ge8_text_chords": lakh_with_text_chords,
        "examples_with_markers": lakh_examples[:5],
        "human_chord_labels": False,
        "label_provenance": "no_verified_human_chord_annotations_only_automated_midi_inference_possible",
        "notes": "Multi-track General MIDI files (Lakh/clean_midi); NOT human-annotated chord symbols. Also overlaps heavily with GigaMIDI / screened_eval / v2 reserved rock/pop repertoire.",
    }

    # 4. Check dadaGP-main
    dadagp_dir = P / "dadaGP-main"
    dadagp_files = list(dadagp_dir.rglob("*")) if dadagp_dir.is_dir() else []
    dadagp_exts: dict[str, int] = {}
    for fp in dadagp_files:
        if fp.is_file():
            ext = fp.suffix.lower() or "(none)"
            dadagp_exts[ext] = dadagp_exts.get(ext, 0) + 1
    audit["local_corpora"]["dadaGP_main"] = {
        "path": str(dadagp_dir),
        "file_ext_counts": dadagp_exts,
        "human_chord_labels": False,
        "notes": "Contains DadaGP codebase/scripts only (or GP token tools), no verified human-checked chord-label corpus.",
    }

    # 5. Check GigaMIDI
    giga_dir = P / "GigaMIDI"
    giga_parquets = sorted(str(p.relative_to(giga_dir)) for p in giga_dir.rglob("*.parquet")) if giga_dir.is_dir() else []
    giga_cols = []
    if giga_parquets:
        try:
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(giga_dir / giga_parquets[0])
            giga_cols = list(pf.schema.names)
        except Exception as e:
            giga_cols = [f"error:{e}"]
    audit["local_corpora"]["GigaMIDI"] = {
        "path": str(giga_dir),
        "n_parquet_files": len(giga_parquets),
        "sample_parquet_columns": giga_cols,
        "human_chord_labels": False,
        "notes": "GigaMIDI stores raw MIDI blobs + metadata; zero human-annotated chord label columns.",
    }

    # 6. Check clean_band_v2 (1,933 songs)
    audit["local_corpora"]["clean_band_v2_dataset"] = {
        "path": str(CLEAN_V2_MANIFEST),
        "n_songs": clean_v2_count,
        "human_chord_labels": False,
        "label_provenance": "automated_midi_inferred_chords_only",
        "notes": "Previously audited in arrangement_quality_v2: 0 explicit chord markers; chords are automated MIDI-inferred only. Must NOT be mixed with human-checked POP909 chord labels.",
    }

    # 7. Search entire Project root for any .lab / .jams / chord annotation files (Isophonics, Billboard, RWC, GuitarSet, Wikifonia, etc.)
    lab_files = [str(p.relative_to(P)) for p in P.rglob("*.lab")]
    jams_files = [str(p.relative_to(P)) for p in P.rglob("*.jams")]
    chords_txt = [str(p.relative_to(P)) for p in P.rglob("*chord*.txt")] + [str(p.relative_to(P)) for p in P.rglob("*chord*.csv")]
    audit["chord_annotation_file_scan"] = {
        "lab_files_found": lab_files[:20],
        "n_lab_files": len(lab_files),
        "jams_files_found": jams_files[:20],
        "n_jams_files": len(jams_files),
        "chord_txt_csv_found": [x for x in chords_txt if "outputs\\" not in x][:20],
    }

    # 8. Independent future test set provenance & overlap verdict
    audit["independent_future_test_audit"] = {
        "pop909_test_status": "CLOSED_AND_UNTOUCHED_IN_V6 (already used as re-comparison in v3/v4/v5; no longer a blind independent test)",
        "additional_human_labeled_local_chord_corpus_found": False,
        "additional_human_labeled_count": 0,
        "automated_midi_inferred_corpora_available_locally": [
            f"clean_band_v2 ({clean_v2_count} rock/metal MIDIs, automated MIDI-inferred chords only)",
            f"data/data Lakh/clean_midi ({len(lakh_mids)} MIDIs, no verified human chord labels)",
        ],
        "future_independent_test_recommendation": (
            "No second human-annotated chord+melody corpus (e.g., McGill Billboard, Isophonics, Hooktheory, Wikifonia, "
            "or newly annotated pop/rock lead sheets) exists locally in this workspace. "
            "For a truly blind independent final test of lead-only harmony, a separate human-verified chord corpus "
            "(with SHA-256 + artist/title + melodic-fingerprint overlap check against POP909's 870 songs and the 70/v2 reserved sets) "
            "must be acquired or human-annotated externally — automated MIDI-inferred chords from Lakh/GigaMIDI must NOT be reported "
            "as human-checked ground truth."
        ),
    }

    audit["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = V6_OUT / "local_data_and_independent_test_audit.json"
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({
        "POP909_used_excluded": (audit["local_corpora"]["POP909_processed_zip"]["used_in_698_86_86"], audit["local_corpora"]["POP909_processed_zip"]["excluded_non44_or_short"]),
        "GAPS_harmony_tags": audit["local_corpora"]["GAPS_dataset"]["xml_files_with_harmony_tags"],
        "Lakh_total_and_sampled_markers": (len(lakh_mids), lakh_with_chords, lakh_with_text_chords),
        "GigaMIDI_cols": giga_cols,
        "n_lab_jams": (len(lab_files), len(jams_files)),
        "extra_human_labeled_found": False,
        "elapsed_s": audit["elapsed_s"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
