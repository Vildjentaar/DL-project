"""Stage 4 (arrangement_nightly_v2): Isolated Evaluation of Section Energy (v2 vs v3), Riff (v2 vs v3),
Solo (`melodic_v2` 3-case verification: full solo, short answer, zero-gap), and Non-4/4 Meter Scope Audit.

Strict isolation: section energy, riff phrasing, solo, and meter audit are evaluated independently!
"""

from __future__ import annotations

import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo, tempo2bpm

from songgen.cover import band_cover
from songgen.cover import cohesive_band as cb
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.character import source_harmony
from songgen.cover.pilot_data import inspect_midi_meters, read_parts

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
CLEAN_CKPT = ROOT / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
SYNTH_40 = ROOT / "outputs/arrangement_nightly_v2/stage1_metal_gtx/original_40bar_demo/synth_full_metal_demo_40bar.mid"
OUT = ROOT / "outputs/arrangement_nightly_v2/stage4_riff_energy_solo_meter"
OUT.mkdir(parents=True, exist_ok=True)


def _overlap_f1(a: set[int], b: set[int]) -> float:
    return (2.0 * len(a & b) / (len(a) + len(b))) if (a or b) else 1.0


def _measure_energy_and_riff(notes, src_counts: np.ndarray, lead_notes: list[tuple[int, int, int]], bars: int, e_rep: dict) -> dict:
    rhy_steps = {n.step for n in notes if n.role == "rhythm"}
    bas_steps = {n.step for n in notes if n.role == "bass"}
    kick_steps = {n.step for n in notes if n.role == "drums" and n.pitch in (sa.KICK, 35, 36)}

    rhy_att_bar = np.zeros(bars, dtype=float)
    drum_bar = np.zeros(bars, dtype=float)
    back_bar = np.zeros(bars, dtype=float)
    for st in rhy_steps:
        if 0 <= st // 16 < bars:
            rhy_att_bar[st // 16] += 1.0
    for n in notes:
        b = n.step // 16
        if 0 <= b < bars:
            if n.role == "drums":
                drum_bar[b] += 1.0
            if n.role in ("rhythm", "bass", "drums"):
                back_bar[b] += 1.0

    # Measure direct step-level lead-vs-rhythm-offbeat collisions (the exact thing role_guided_v3 targets!)
    lead_occ = set()
    for p, _, d in lead_notes:
        for s in range(int(p), int(p + d)):
            lead_occ.add(s)
    rhy_offbeat_lead_collisions = sum(1 for st in rhy_steps if (st % 8 != 0) and (st in lead_occ))

    lead_onsets_bar = np.zeros(bars, dtype=int)
    for p, _, d in lead_notes:
        if d > 0 and (p // 16) < bars:
            lead_onsets_bar[p // 16] += 1
    busy_bars = [b for b in range(bars) if lead_onsets_bar[b] >= 5]
    tiers = e_rep.get("tiers", ["mid"] * bars)
    high_bars = [b for b in range(bars) if b < len(tiers) and tiers[b] == "high"]
    high_busy = [b for b in busy_bars if b < len(tiers) and tiers[b] == "high"]

    act_corr = float(np.corrcoef(src_counts, back_bar)[0, 1]) if (np.std(src_counts) > 1e-6 and np.std(back_bar) > 1e-6) else 0.0
    return {
        "bar_activity_corr": round(act_corr, 4),
        "guitar_bass_lock": round(_overlap_f1(rhy_steps, bas_steps), 4),
        "bass_kick_lock": round(_overlap_f1(bas_steps, kick_steps), 4),
        "busy_lead_rhy_attacks": round(float(np.mean(rhy_att_bar[busy_bars])), 3) if busy_bars else None,
        "high_busy_rhy_attacks": round(float(np.mean(rhy_att_bar[high_busy])), 3) if high_busy else None,
        "high_drum_events": round(float(np.mean(drum_bar[high_bars])), 2) if high_bars else None,
        "rhy_offbeat_lead_collisions": int(rhy_offbeat_lead_collisions),
        "turnarounds": int(e_rep.get("phrase4_turnarounds", 0)),
        "stops": int(e_rep.get("phrase_answer_stops", 0)),
        "fills": int(e_rep.get("phrase_answer_fills", 0)),
        "skipped_core_kept": int(e_rep.get("phrase_answer_skipped_core_kept", 0)),
    }


def _bars_1_to_3_exact(ref_notes, cand_notes, sections: list[dict]) -> bool:
    core_bars = set()
    for sec in sections:
        sb = int(sec["bars_one_based"][0]) - 1
        eb = int(sec["bars_one_based"][1])
        for b in range(sb, eb):
            if ((b - sb) % 4 != 3) and (b != eb - 1):
                core_bars.add(b)
    r1 = sorted((n.step, n.pitch, n.kind) for n in ref_notes if n.role == "rhythm" and (n.step // 16) in core_bars)
    r2 = sorted((n.step, n.pitch, n.kind) for n in cand_notes if n.role == "rhythm" and (n.step // 16) in core_bars)
    return r1 == r2


def _make_meter_test_midi(path: Path, meters: list[tuple[int, int, int]]) -> None:
    """Create a synthetic MIDI with specified [(tick, num, den), ...] time signatures + simple melody."""
    mid = MidiFile(type=1, ticks_per_beat=480)
    t0 = MidiTrack([
        MetaMessage("track_name", name="Tempo", time=0),
        MetaMessage("set_tempo", tempo=bpm2tempo(120), time=0),
    ])
    prev = 0
    for tk, num, den in sorted(meters):
        t0.append(MetaMessage("time_signature", numerator=num, denominator=den, time=tk - prev))
        prev = tk
    t1 = MidiTrack([MetaMessage("track_name", name="lead", time=0)])
    for i in range(16):
        t1.append(Message("note_on", note=64 + (i % 5), velocity=96, channel=0, time=0 if i == 0 else 240))
        t1.append(Message("note_off", note=64 + (i % 5), velocity=0, channel=0, time=240))
    mid.tracks.extend([t0, t1])
    mid.save(path)


def _make_zero_gap_midi(path: Path) -> None:
    """Create an 8-bar 4/4 MIDI with continuous active lead in every bar (ZERO solo/short-answer gap!)."""
    mid = MidiFile(type=1, ticks_per_beat=480)
    t0 = MidiTrack([
        MetaMessage("track_name", name="Tempo", time=0),
        MetaMessage("set_tempo", tempo=bpm2tempo(120), time=0),
        MetaMessage("time_signature", numerator=4, denominator=4, time=0),
    ])
    tl = MidiTrack([MetaMessage("track_name", name="lead", time=0)])
    tg = MidiTrack([MetaMessage("track_name", name="guitar", time=0)])
    for b in range(8):
        for p in (0, 4, 8, 12):
            tl.append(Message("note_on", note=64 + ((b + p) % 7), velocity=96, channel=0, time=0))
            tl.append(Message("note_off", note=64 + ((b + p) % 7), velocity=0, channel=0, time=480))
            tg.append(Message("note_on", note=40, velocity=92, channel=1, time=0))
            tg.append(Message("note_off", note=40, velocity=0, channel=1, time=480))
    mid.tracks.extend([t0, tl, tg])
    mid.save(path)


def run_solo_3case_verification(planner) -> dict:
    """Verify melodic_v2 across all 3 required cases: (1) full 4-bar solo, (2) 2-bar short answer, (3) zero-gap."""
    from nightly_stage4_riff_energy_solo import _make_short_answer_synthetic, _verify_solo_midi
    from run_v3_symbolic_evaluation import symbolic_midi_check

    sdir = OUT / "solo_3case"
    sdir.mkdir(parents=True, exist_ok=True)
    short_in = sdir / "case2_short_answer_8bar.mid"
    zero_in = sdir / "case3_zero_gap_8bar.mid"
    _make_short_answer_synthetic(short_in)
    _make_zero_gap_midi(zero_in)

    out = {}
    for cname, src_p in [("full_4bar_solo_synth40", SYNTH_40), ("short_2bar_answer", short_in), ("zero_gap_continuous", zero_in)]:
        raw = src_p.read_bytes()
        parts = read_parts(raw)
        src_mid = MidiFile(src_p)
        lk = band_cover.select_lead_key(parts, None)
        lead = monophonic(parts[lk])
        bars = max(8, (max(p + d for ns in parts.values() for p, _, d in ns) + 15) // 16)
        lead = [(p, pt, min(d, bars * 16 - p)) for p, pt, d in lead if p < bars * 16]
        tempo = next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120)

        m_no = sdir / f"{cname}_nosolo.mid"
        m_yes = sdir / f"{cname}_melodic_v2.mid"
        rep_no = band_cover.write_source_aware_cover(
            m_no, planner, src_mid, parts, lk, lead, bars, tempo, "metal",
            mode="E", full_song=True, add_solo=False, solo_mode="melodic_v2",
            preserve_source_lead=True, guitar_articulation="tab_pick_v1",
            section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
        )
        rep_yes = band_cover.write_source_aware_cover(
            m_yes, planner, src_mid, parts, lk, lead, bars, tempo, "metal",
            mode="E", full_song=True, add_solo=True, solo_mode="melodic_v2",
            preserve_source_lead=True, guitar_articulation="tab_pick_v1",
            section_energy_mode="role_guided_v3", harmony_color_mode="color_layer_v1",
        )
        sym = symbolic_midi_check(m_yes, src_p, lk, 1, bars)
        def _sig(mp, names):
            m = MidiFile(mp)
            return {t.name: [(e.type, getattr(e, "note", None), getattr(e, "velocity", None), e.time) for e in t] for t in m.tracks if t.name in names}
        backing_unchanged = _sig(m_no, ("lead", "bass", "rhythm", "drums")) == _sig(m_yes, ("lead", "bass", "rhythm", "drums"))
        out[cname] = {
            "lead_exact_match": sym["lead_exact_match"],
            "tempo_exact_match": sym["tempo_map_exact_match"],
            "backing_unchanged_vs_nosolo": backing_unchanged,
            **_verify_solo_midi(m_yes, rep_yes, lead),
        }
    return out


def run_non44_meter_scope_audit() -> dict:
    """Test 3/4, 6/8, and 4/4->3/4 meter-change inputs via parser & CLI: verify clean explicit rejection (no distortion!)."""
    mdir = OUT / "meter_scope_audit"
    mdir.mkdir(parents=True, exist_ok=True)
    cases = [
        ("constant_3_4", [(0, 3, 4)]),
        ("constant_6_8", [(0, 6, 8)]),
        ("change_4_4_to_3_4", [(0, 4, 4), (4 * 4 * 480, 3, 4)]),
        ("redundant_4_4_valid", [(0, 4, 4), (4 * 4 * 480, 4, 4)]),
    ]
    res = {}
    for name, ms in cases:
        p = mdir / f"{name}.mid"
        _make_meter_test_midi(p, ms)
        info = inspect_midi_meters(MidiFile(p))
        r = subprocess.run([
            sys.executable, "-m", "songgen.cover.cover_song",
            str(p), str(CLEAN_CKPT), "-", str(mdir / f"out_{name}"),
            "--style", "metal", "--arrangement-mode", "E", "--midi-only",
        ], capture_output=True, text=True)
        res[name] = {
            "meter_inspection": info,
            "cli_returncode": r.returncode,
            "explicit_non44_error_message": ("unsupported non-4/4" in (r.stderr + r.stdout).lower()),
            "cli_msg_tail": (r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else "",
        }
    return res


def main() -> None:
    from run_section_energy_eval_v1 import MOTIF_DEV_6
    planner = band_cover.load_planner(CLEAN_CKPT)

    dev_entries = [{"label": e.get("label") or e["tag"], "path": Path(e["path"]), "kind": "motif_dev"} for e in MOTIF_DEV_6 if Path(e["path"]).is_file()]
    if SYNTH_40.is_file():
        dev_entries.append({"label": "synth_40bar_demo", "path": SYNTH_40, "kind": "synthetic"})

    energy_rows = []
    riff_rows = []

    for item in dev_entries:
        raw = item["path"].read_bytes()
        parts = read_parts(raw)
        src_mid = MidiFile(file=BytesIO(raw))
        lk = band_cover.select_lead_key(parts, None)
        lead = monophonic(parts[lk])
        bars = max(8, (max(p + d for ns in parts.values() for p, _, d in ns) + 15) // 16)
        lead = [(p, pt, min(d, bars * 16 - p)) for p, pt, d in lead if p < bars * 16]

        harmony, groove = band_cover.plan(planner, lead, bars, "metal")
        role_events = band_cover.arrange(lead, harmony, groove, "metal", thresholds=planner.groove_thresholds)
        a_notes = sa.to_notes(role_events)
        win_parts = sa.slice_parts(parts, 0, bars)
        chords = source_harmony(src_mid, win_parts, lk, bars * 2, use_markers=True)
        bar_cnts = sa.bar_activity(win_parts, lk, bars)
        levels, flat = sa.activity_levels(bar_cnts, full_song=True)
        lead_bars = sa.lead_activity(lead, bars)

        # 1. Section energy isolation (riff=legacy fixed!)
        em = {}
        for se in ("legacy", "role_guided_v1", "role_guided_v2", "role_guided_v3"):
            ns, er = cb.build_cohesive_mode_e(
                a_notes, chords, levels, flat, lead_bars, lead, "metal", bars,
                full_song=True, counts=bar_cnts, guitar_articulation="tab_pick_v1",
                riff_phrase_mode="legacy", section_energy_mode=se, harmony_color_mode="color_layer_v1",
                window_parts=win_parts, lead_key=lk,
            )
            em[se] = _measure_energy_and_riff(ns, bar_cnts, lead, bars, er)
        energy_rows.append({"song": item["label"], "kind": item["kind"], "bars": bars, **em})

        # 2. Riff phrasing isolation (section_energy=role_guided_v1 fixed!)
        rm, r_notes, r_reps = {}, {}, {}
        for rp in ("legacy", "phrase_answer_v1", "phrase_answer_v2", "phrase_answer_v3"):
            ns, er = cb.build_cohesive_mode_e(
                a_notes, chords, levels, flat, lead_bars, lead, "metal", bars,
                full_song=True, counts=bar_cnts, guitar_articulation="tab_pick_v1",
                riff_phrase_mode=rp, section_energy_mode="role_guided_v1", harmony_color_mode="color_layer_v1",
                window_parts=win_parts, lead_key=lk,
            )
            r_notes[rp], r_reps[rp] = ns, er
            m = _measure_energy_and_riff(ns, bar_cnts, lead, bars, er)
            if rp != "legacy":
                m["bars_1_to_3_core_exact"] = _bars_1_to_3_exact(r_notes["legacy"], ns, r_reps["legacy"].get("sections", []))
            rm[rp] = m
        riff_rows.append({"song": item["label"], "kind": item["kind"], "bars": bars, **rm})

    md_e = [r for r in energy_rows if r["kind"] == "motif_dev"]
    md_r = [r for r in riff_rows if r["kind"] == "motif_dev"]
    def _avg(rows, m, k):
        vs = [r[m][k] for r in rows if r[m].get(k) is not None]
        return round(float(np.mean(vs)), 4) if vs else None

    energy_avg = {
        se: {k: _avg(md_e, se, k) for k in ("bar_activity_corr", "guitar_bass_lock", "bass_kick_lock",
                                            "busy_lead_rhy_attacks", "high_busy_rhy_attacks", "high_drum_events",
                                            "rhy_offbeat_lead_collisions")}
        for se in ("legacy", "role_guided_v1", "role_guided_v2", "role_guided_v3")
    }
    riff_avg = {
        rp: {
            **{k: _avg(md_r, rp, k) for k in ("bar_activity_corr", "guitar_bass_lock", "bass_kick_lock",
                                              "busy_lead_rhy_attacks", "rhy_offbeat_lead_collisions")},
            "total_turnarounds": sum(r[rp]["turnarounds"] for r in md_r),
            "total_stops": sum(r[rp]["stops"] for r in md_r),
            "total_fills": sum(r[rp]["fills"] for r in md_r),
            "total_skipped_core_kept": sum(r[rp]["skipped_core_kept"] for r in md_r),
            "all_core_exact": all(r[rp].get("bars_1_to_3_core_exact", True) for r in md_r),
        }
        for rp in ("legacy", "phrase_answer_v1", "phrase_answer_v2", "phrase_answer_v3")
    }

    solo_3case = run_solo_3case_verification(planner)
    meter_audit = run_non44_meter_scope_audit()

    report = {
        "energy_motif_dev_avg": energy_avg,
        "riff_motif_dev_avg": riff_avg,
        "energy_per_song": energy_rows,
        "riff_per_song": riff_rows,
        "solo_3case_verification": solo_3case,
        "non44_meter_scope_audit": meter_audit,
    }
    (OUT / "stage4_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("=== STAGE 4 ENERGY (motif_dev avg) ===")
    print(json.dumps(energy_avg, indent=2))
    print("=== STAGE 4 RIFF (motif_dev avg) ===")
    print(json.dumps(riff_avg, indent=2))
    print("=== STAGE 4 SOLO 3-CASE ===")
    print(json.dumps(solo_3case, indent=2))
    print("=== STAGE 4 METER SCOPE AUDIT ===")
    print(json.dumps(meter_audit, indent=2))


if __name__ == "__main__":
    main()
