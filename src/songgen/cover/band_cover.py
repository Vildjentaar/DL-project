"""Arrange a MIDI melody with a learned shared harmony and band groove plan."""

import argparse
from math import ceil
import json
from pathlib import Path

from mido import MidiFile, tempo2bpm
import numpy as np
import torch

from ..data.drums import CLASS_INDEX
from ..tokens.encode import Event
from .band_plan import CHORD_STEPS, CHORDS, DRUM_ROLES, QUALITY, SLOTS, STEPS, STYLES, melody_features, monophonic, smooth_chords
from .band_train import BandPlanner
from .character import decode_joint_attacks, load_character_adapter, preserve_midi_expression, silent_slots, source_harmony, source_profile
from .pilot_data import choose_roles, read_parts
from .prototype import PROGRAMS, write_midi
from . import source_aware as sa


PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
DEFAULT_PLANNER_CHECKPOINT = Path("models/symbolic-cover/band_planner.pt")


def select_lead_key(parts, track):
    candidates = [part for part in parts if part[1] != 9 and not 32 <= part[2] <= 39]
    chosen = choose_roles(parts) if track is None else None
    if track is not None:
        candidates = [part for part in candidates if part[0] == track]
    if not candidates:
        raise ValueError("Expected a 4/4 MIDI with a pitched melody on the selected track")
    if chosen:
        return next(key for key in candidates if parts[key] is chosen["lead"])
    return max(candidates, key=lambda k: (
        any(label in k[3] for label in ("lead", "vocal", "melod", "solo", "voice")),
        len({n[0] for n in parts[k]}) / len(parts[k]), len(parts[k])
    ))


def select_lead_key_for_window(parts, track, start_bar, bars):
    """Select the lead track for an approved window without moving the window or peeking at outputs.

    Preserves select_lead_key(parts, track) whenever that full-song lead has >=1 note onset
    inside [start_bar, start_bar + bars). Only when the full-song lead is completely silent in
    the approved window (and track is None) does it fall back to applying the exact same
    select_lead_key rule to the window's active tracks.
    """
    primary = select_lead_key(parts, track)
    start_step = (start_bar - 1) * 16
    end_step = start_step + bars * 16
    if any(start_step <= pos < end_step for pos, _, _ in parts[primary]):
        return primary, "full_song_lead"
    if track is not None:
        raise ValueError(f"Selected track {track} has no notes in bars {start_bar}..{start_bar + bars - 1}")
    win_parts = {}
    for key, notes in parts.items():
        sliced = [(pos - start_step, p, min(d, end_step - pos)) for pos, p, d in notes if start_step <= pos < end_step]
        if sliced:
            win_parts[key] = sliced
    active_melodic = [k for k in win_parts if k[1] != 9 and not 32 <= k[2] <= 39]
    if not active_melodic:
        raise ValueError(f"No active pitched lead track in bars {start_bar}..{start_bar + bars - 1}")
    return select_lead_key(win_parts, None), "window_active_fallback"


def select_lead(path, track):
    parts = read_parts(path.read_bytes())
    return monophonic(parts[select_lead_key(parts, track)])


def events(pos, pitch, duration):
    return Event(*divmod(pos, 16), pitch, duration)


@torch.inference_mode()
def plan(model, notes, bars, style="unknown", *, adapter=None, profile=None):
    width = SLOTS * STEPS
    features = []
    slots = bars * 16 // STEPS
    if model.conditioned:
        last = max(0, slots - SLOTS)
        offsets = sorted(set(range(0, last + 1, SLOTS // 2)) | {last})
    else:
        offsets = range(0, slots, SLOTS)
    for offset_slot in offsets:
        offset = offset_slot * STEPS
        # Include a note held across an eight-bar phrase boundary in the next phrase's context.
        window = [(max(0, pos-offset), pitch, min(pos+duration, offset+width)-max(pos, offset))
                  for pos, pitch, duration in notes if pos < offset+width and pos+duration > offset]
        features.append(melody_features(window))
    tags = torch.full((len(features),), STYLES[style], dtype=torch.long)
    chord, rhythm = model(torch.from_numpy(np.stack(features)), tags)
    joint = None
    if adapter is not None:
        profiles = [profile[np.minimum(np.arange(SLOTS) + offset, slots - 1)] for offset in offsets]
        controls = torch.from_numpy(np.stack(profiles))
        if hasattr(adapter, "joint_logits"):
            joint = adapter.joint_logits(rhythm, controls, tags).softmax(-1).numpy()
            rhythm = adapter.reference(rhythm, controls, tags)
        else:
            rhythm = adapter(rhythm, controls, tags)
    harmonic = np.zeros((slots, 36), dtype=np.float32)
    groove = np.zeros((slots, 5, STEPS), dtype=np.float32)
    weights = np.zeros(slots, dtype=np.float32)
    combinations = np.zeros((slots, STEPS, 32), dtype=np.float32) if joint is not None else None
    center = 1 + np.minimum(np.arange(SLOTS), np.arange(SLOTS)[::-1])
    for index, (offset, chord_window, rhythm_window) in enumerate(zip(
            offsets, chord.log_softmax(-1).numpy(), rhythm.sigmoid().numpy())):
        count = min(SLOTS, slots - offset)
        target = slice(offset, offset + count)
        weight = center[:count]
        harmonic[target] += chord_window[:count] * weight[:, None]
        groove[target] += rhythm_window[:count] * weight[:, None, None]
        if combinations is not None:
            combinations[target] += joint[index, :count] * weight[:, None, None]
        weights[target] += weight
    harmonic /= weights[:, None]
    groove /= weights[:, None, None]
    if combinations is not None:
        patterns = adapter.patterns.numpy()
        thresholds = np.asarray(model.groove_thresholds or [0.5] * 5)
        budgets = (groove >= thresholds[None, :, None]).sum(axis=(1, 2))
        groove = decode_joint_attacks(np.log(np.maximum(combinations, 1e-10)), patterns, budgets)
    return smooth_chords(harmonic), groove


def positions(probs, threshold, mandatory=()):
    return sorted({step for step, probability in enumerate(probs) if probability >= threshold} | set(mandatory))


def arrange(notes, harmony, groove, style, thresholds=None, *, source_chords=None, rests=(),
            riff_slots=(), bass_attack_table=None):
    result = {"lead": [events(*note) for note in notes], "bass": [], "rhythm": [], "drums": []}
    for slot, (chord, pattern) in enumerate(zip(harmony, groove)):
        if slot in rests:
            continue
        start = slot * STEPS
        root, quality = CHORDS[chord]
        original = source_chords[slot] if source_chords is not None else None
        bass_root = original.bass if original else root
        bass = 28 + (bass_root - 28) % 12
        guitar = 40 + (root - 40) % 12
        accent = slot % 2 == 0
        ending = slot == len(harmony) - 1
        if thresholds is not None:
            change = slot == 0 or slot - 1 in rests or harmony[slot] != harmony[slot - 1]
            if slot and source_chords is not None:
                change = change or original != source_chords[slot - 1]
            anchors = (0,) if change else ()
            bass_steps = positions(pattern[0], thresholds[0], anchors)
            guitar_steps = positions(pattern[1], thresholds[1], () if slot in riff_slots else anchors)
            durations = 2 if style == "metal" else 4
            voicing = (0, 7, 12) if style == "metal" else CHORD_STEPS[quality]
            hat_steps = ()
        elif style == "metal":
            bass_steps = positions(pattern[0], 0.24, (0, 2, 4, 6))
            guitar_steps = positions(pattern[1], 0.24, (0, 2, 4, 6))
            durations = 1
            voicing = (0, 7, 12)
            hat_steps = (0, 2, 4, 6)
        else:
            bass_steps = positions(pattern[0], 0.36, (0,))
            guitar_steps = positions(pattern[1], 0.36, (0,))
            durations = 3
            voicing = CHORD_STEPS[quality]
            hat_steps = (0, 4)
        if original is not None:
            voicing = original.tones
            if style == "metal" and len(voicing) < 4:
                voicing = (*voicing, 12)
        if ending:
            guitar_steps = [0]
            durations = STEPS
        use_tab_bass = (thresholds is not None and bass_attack_table is not None
                        and slot in riff_slots and bool(bass_steps) and bool(guitar_steps))
        if use_tab_bass:
            # Estimate how many attacks belong in the phrase from paired tabs.
            # Preserve harmonic anchors and avoid increasing the original density.
            current = set(guitar_steps)
            previous = set()
            if slot > 0 and slot % 2:
                previous = {s-STEPS for s in positions(groove[slot-1, 1], thresholds[1])}
            probabilities = {
                step: bass_attack_table[(slot % 2)*STEPS+step][
                    int(step in current)+2*int(step-1 in (current | previous))]
                for step in range(STEPS)
            }
            budget = int(np.clip(round(sum(probabilities.values())), min(2, len(bass_steps)), len(bass_steps)))
            ranked = sorted((step for step in probabilities if step not in anchors),
                            key=lambda step: (-(probabilities[step]+0.10*(step in bass_steps)), step))
            bass_steps = sorted((*anchors, *ranked[:budget-len(anchors)]))
        for stream, pitches, starts in (("bass", (bass,), bass_steps),
                                        ("rhythm", tuple(guitar + pitch for pitch in voicing), guitar_steps)):
            for index, step in enumerate(starts):
                end = starts[index + 1] if index + 1 < len(starts) else STEPS
                gate = max(4, durations) if stream == "bass" and use_tab_bass else durations
                result[stream].extend(events(start + step, pitch, min(end - step, gate)) for pitch in pitches)
        for row, drum in enumerate(DRUM_ROLES, 2):
            if thresholds is not None:
                mandatory = (0,) if row == 2 and slot == 0 else ()
                threshold = thresholds[row]
            else:
                mandatory = (0,) if row == 2 and accent else (4,) if row == 3 else hat_steps if row == 4 else ()
                threshold = 0.37
            steps = positions(pattern[row], threshold, mandatory)
            result["drums"].extend(events(start + step, drum, 0) for step in steps)
        if slot % 8 == 0 or ending:
            result["drums"].append(events(start, CLASS_INDEX["crash"], 0))
    return result


def load_planner(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("arch") == "band_planner_v2_joint":
        from .joint_groove import load_joint_groove_checkpoint
        model, _ = load_joint_groove_checkpoint(Path(checkpoint))
        return model
    if state.get("arch") == "band_planner_v2":
        from .band_planner_v2 import BandPlannerV2
        model = BandPlannerV2(
            d_root=int(state.get("d_root", 48)),
            d_step=int(state.get("d_step", 128)),
            dropout=0.0,
            conditioned=state.get("conditioned", True),
            use_slot_attn=bool(state.get("use_slot_attn", False)),
        )
    else:
        model = BandPlanner(state["width"], conditioned=state.get("conditioned", False))
    model.load_state_dict(state["state_dict"])
    model.groove_thresholds = state.get("groove_thresholds", [0.36] * 5 if model.conditioned else None)
    return model.eval()


def write_cover(path, model, notes, bars, tempo, style):
    harmony, groove = plan(model, notes, bars, style)
    role_events = arrange(notes, harmony, groove, style, thresholds=model.groove_thresholds)
    path.parent.mkdir(parents=True, exist_ok=True)
    programs = {**PROGRAMS, "rhythm": 30 if style == "metal" else 29}
    write_midi(path, role_events, tempo, bars=bars, programs=programs)
    return {"style": style, "tempo": tempo, "bars": bars, "arrangement_mode": "A",
            "learned_groove": model.conditioned,
            "notes_by_role": {role: len(role_notes) for role, role_notes in role_events.items()},
            "chords": [f"{PITCH_NAMES[root]} {QUALITY[quality]}" for root, quality in (CHORDS[k] for k in harmony)]}


def write_source_aware_cover(path, model, source, parts, lead_key, notes, bars, tempo, style,
                             *, mode="D", start_bar=1, use_markers=True, full_song=False,
                             add_solo=False, solo_mode="legacy", preserve_source_lead=False,
                             tempo_override=None, energy_profile=None, riff_selector_checkpoint=None,
                             riff_selector_scope="all", guitar_articulation="legacy",
                             riff_phrase_mode="legacy",
                             section_energy_mode="legacy", harmony_color_mode="legacy",
                             ignore_source_chords=False, velocity_model_checkpoint=None,
                             busy_lead_velocity_cap=False,
                             lead_harmony_checkpoint=None, silent_reranker_checkpoint=None,
                             harmony_override=None,
                             riff_cell_ranker_checkpoint=None,
                             riff_cell_ranker_scope="off",
                             riff_cell_ranker_alpha=0.0,
                             riff_cell_ranker_margin=0.0,
                             riff_cell_ranker_probs8=None,
                             riff_cell_ranker_probs_mode="auto"):
    """Generate a single-checkpoint cover in mode A (control), B, C, D, E, or E2 without legacy neural adapters."""
    if mode not in ("A", "B", "C", "D", "E", "E2"):
        raise ValueError(f"Unsupported arrangement mode: {mode}")
    if mode == "A":
        meta = write_cover(path, model, notes, bars, tempo, style)
        if preserve_source_lead and source is not None:
            sa.preserve_source_lead_and_tempo(path, source, lead_key, start_bar, bars, tempo_override=tempo_override)
        return meta
    harmony, groove = plan(model, notes, bars, style)
    silent_reranker_info = None
    if silent_reranker_checkpoint is not None and lead_harmony_checkpoint is None:
        raise ValueError(
            "silent_reranker_checkpoint requires lead_harmony_checkpoint (lead-only mode); "
            "multi-track mode must not load V7 silent reranker."
        )
    if harmony_override is not None:
        harmony = [int(k) for k in harmony_override[:bars * 16 // STEPS]]
    elif lead_harmony_checkpoint is not None:
        ckpt_p = Path(lead_harmony_checkpoint)
        blob_hdr = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        if blob_hdr.get("format") == "lead_harmony_v8_crf":
            from .lead_harmony import chord24_to_36
            from .lead_harmony_v8_crf import load_v8_crf_checkpoint, predict_v8_crf_harmony_detailed
            lh_model, lh_blob = load_v8_crf_checkpoint(ckpt_p)
            det8 = predict_v8_crf_harmony_detailed(notes, bars, lh_model, lh_blob)
            if silent_reranker_checkpoint is not None:
                from .long_gap_harmony_v8 import LongGapPhraseBridgeNet, extract_long_gap_top3_spans
                from .silent_reranker_v7 import (
                    apply_silent_reranker_to_song,
                    compute_lead_slot_activity_and_silent_bars,
                    extract_silent_top3_spans,
                    load_silent_reranker_checkpoint,
                )
                v7_model, v7_blob = load_silent_reranker_checkpoint(Path(silent_reranker_checkpoint))
                act_steps, sil_mask = compute_lead_slot_activity_and_silent_bars(notes, bars)
                if isinstance(v7_model, LongGapPhraseBridgeNet):
                    spans = extract_long_gap_top3_spans(
                        det8["marginal_logp24"], det8["path24"], det8["p_change"], act_steps, sil_mask, notes
                    )
                else:
                    spans = extract_silent_top3_spans(
                        det8["marginal_logp24"], det8["path24"], det8["p_change"], act_steps, sil_mask
                    )
                tau = float(v7_blob.get("margin_tau", 0.05))
                pred24, sr_meta = apply_silent_reranker_to_song(
                    v7_model, spans, det8["path24"], sil_mask, torch.device("cpu"), margin_tau=tau
                )
                silent_reranker_info = {
                    **sr_meta,
                    "changed_outside_silent_bars": int(((pred24 != det8["path24"]) & (~sil_mask)).sum()),
                    "n_intervened": int(((pred24 != det8["path24"]) & sil_mask).sum()),
                    "base_harmony_format": "lead_harmony_v8_crf",
                }
                harmony = [int(k) for k in chord24_to_36(pred24)]
            else:
                harmony = [int(k) for k in det8["path36"]]
        elif blob_hdr.get("format") == "lead_harmony_v4":
            from .lead_harmony_v4 import load_v4_checkpoint, predict_v4_harmony_36
            lh_model, lh_blob = load_v4_checkpoint(ckpt_p)
            if silent_reranker_checkpoint is not None:
                from .silent_reranker_v7 import load_silent_reranker_checkpoint, predict_v4_with_v7_harmony_36
                v7_model, v7_blob = load_silent_reranker_checkpoint(Path(silent_reranker_checkpoint))
                pred36, silent_reranker_info = predict_v4_with_v7_harmony_36(
                    notes, bars, lh_model, lh_blob, v7_model, v7_blob
                )
                harmony = [int(k) for k in pred36]
            else:
                harmony = [int(k) for k in predict_v4_harmony_36(notes, bars, lh_model, lh_blob)]
        else:
            if silent_reranker_checkpoint is not None:
                raise ValueError("silent_reranker_checkpoint requires a lead_harmony_v4 checkpoint")
            from .lead_harmony import load_lead_harmony_checkpoint, predict_lead_only_harmony_36
            lh_model, lh_dec, _ = load_lead_harmony_checkpoint(ckpt_p)
            harmony = [int(k) for k in predict_lead_only_harmony_36(notes, bars, lh_model, lh_dec)]
    role_events = arrange(notes, harmony, groove, style, thresholds=model.groove_thresholds)
    a_notes = sa.to_notes(role_events)
    window_parts = sa.slice_parts(parts, start_bar - 1, bars)
    slots = bars * 16 // STEPS
    # Chord markers on `source` are referenced to tick 0; only read markers when starting at bar 1.
    if ignore_source_chords:
        chords = [None] * slots
    else:
        chords = source_harmony(source if start_bar == 1 else None, window_parts, lead_key,
                                slots, use_markers=use_markers and start_bar == 1)
    counts = sa.bar_activity(window_parts, lead_key, bars)
    if energy_profile is not None and len(energy_profile) >= bars * 2:
        audio_bar = np.array([float(energy_profile[2 * b:2 * b + 2, 0].mean()) for b in range(bars)])
        c_max = float(counts.max()) if counts.max() > 0 else 1.0
        a_max = float(audio_bar.max()) if audio_bar.max() > 0 else 1.0
        counts = np.where((counts > 0) | (audio_bar > 0.04 * a_max),
                          0.5 * (counts / c_max) * 40.0 + 0.5 * (audio_bar / a_max) * 40.0, 0.0)
    if float(counts.max()) <= 0.0 and notes:
        # Strictly melody-only MIDI input (no non-lead backing tracks): derive bar activity from melody
        # so full_song=True arranges the full band instead of treating every bar as backing silence.
        mel_counts = np.zeros(bars, dtype=float)
        for pos, _, _ in notes:
            b = int(pos) // 16
            if 0 <= b < bars:
                mel_counts[b] += 1.0
        for b in range(bars):
            if mel_counts[b] > 0:
                counts[b] = 8.0 + 2.0 * min(8.0, mel_counts[b])
            elif b > 0 and b + 1 < bars and mel_counts[b - 1] > 0 and mel_counts[b + 1] > 0:
                counts[b] = 10.0
    levels, flat = sa.activity_levels(counts, full_song=full_song)
    lead_bars = sa.lead_activity(notes, bars)
    rests = silent_slots(window_parts, slots) if full_song else set()
    solo_window = None
    solo_notes = []
    pitch_curves = None
    solo_kind = None
    if add_solo and mode in ("D", "E", "E2"):
        solo_window = sa.find_solo_window(notes, counts, bars, solo_bars=4)
        if solo_window is not None:
            solo_kind = "full_4bar"
            if solo_mode == "melodic_v2":
                from . import cohesive_v2 as cv2
                solo_notes, pitch_curves = cv2.build_melodic_solo_v2(notes, chords, solo_window[0], solo_bars=4)
            elif solo_mode == "phrased":
                from . import cohesive_band as cb
                solo_notes, pitch_curves = cb.build_phrased_solo(notes, chords, solo_window[0], solo_bars=4)
            else:
                solo_notes = sa.build_solo_notes(notes, chords, solo_window[0], solo_bars=4)
        elif solo_mode == "melodic_v2" and mode in ("E", "E2"):
            from . import cohesive_v2 as cv2
            short_win = cv2.find_short_guitar_answer_window(notes, counts, bars, answer_bars=2)
            if short_win is not None:
                solo_window = short_win
                solo_kind = "short_2bar_answer"
                solo_notes, pitch_curves = cv2.build_melodic_solo_v2(notes, chords, short_win[0], solo_bars=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    programs = {**PROGRAMS, "rhythm": 30 if style == "metal" else 29, "guitar_feature": 30}
    if mode == "E2":
        from . import cohesive_band as cb
        from . import cohesive_v2 as cv2
        selector = cv2.load_riff_selector(Path(riff_selector_checkpoint)) if riff_selector_checkpoint else None
        chosen, e2_report = cv2.build_cohesive_mode_e2(
            a_notes, chords, levels, flat, lead_bars, notes, style, bars,
            full_song=full_song, counts=counts, rests=rests,
            solo_notes=solo_notes, solo_window=solo_window,
            window_parts=window_parts, lead_key=lead_key, riff_selector=selector,
            selector_scope=riff_selector_scope,
        )
        edits = {"tiers": e2_report.get("tiers", []), "E2": {k: v for k, v in e2_report.items() if k != "tiers"}}
        cb.write_articulated_notes_midi(path, chosen, tempo, bars=bars, programs=programs, pitch_curves=pitch_curves)
    elif mode == "E":
        from . import cohesive_band as cb
        ranker_probs8 = riff_cell_ranker_probs8
        if riff_cell_ranker_scope not in ("off", "small_edit_rule") and ranker_probs8 is None:
            from .joint_cell_ranker import compute_bgk_probs8
            ranker_model = load_planner(riff_cell_ranker_checkpoint) if riff_cell_ranker_checkpoint is not None else model
            ranker_probs8 = compute_bgk_probs8(ranker_model, notes, bars, style, mode=riff_cell_ranker_probs_mode)
        arrangement_solo_window = solo_window if solo_kind == "full_4bar" else None
        chosen, e_report = cb.build_cohesive_mode_e(
            a_notes, chords, levels, flat, lead_bars, notes, style, bars,
            full_song=full_song, counts=counts, rests=rests,
            solo_notes=solo_notes, solo_window=arrangement_solo_window,
            prepare_post_solo=(solo_mode in ("phrased", "melodic_v2") and arrangement_solo_window is not None),
            guitar_articulation=guitar_articulation,
            riff_phrase_mode=riff_phrase_mode,
            section_energy_mode=section_energy_mode,
            harmony_color_mode=harmony_color_mode,
            planner_harmony=harmony,
            window_parts=window_parts,
            lead_key=lead_key,
            riff_cell_ranker_probs8=ranker_probs8,
            riff_cell_ranker_scope=riff_cell_ranker_scope,
            riff_cell_ranker_alpha=riff_cell_ranker_alpha,
            riff_cell_ranker_margin=riff_cell_ranker_margin,
        )
        if velocity_model_checkpoint is not None and source is not None:
            from .velocity_accent import apply_role_velocity_models, load_velocity_models
            v_models, v_meta = load_velocity_models(Path(velocity_model_checkpoint))
            chosen, v_stats = apply_role_velocity_models(
                chosen, v_models, source, window_parts, lead_key, levels,
                e_report.get("tiers", ["mid"] * bars), start_bar, bars,
                accent_thresholds=v_meta.get("thresholds"),
                lead_notes=notes,
                busy_lead_cap=busy_lead_velocity_cap,
                role_configs=v_meta.get("role_configs"),
            )
            e_report["velocity_model_stats"] = v_stats
        elif busy_lead_velocity_cap and source is not None:
            from .velocity_accent import apply_busy_lead_velocity_cap, extract_lead_bar_velocities
            lb_vels = extract_lead_bar_velocities(source, lead_key, start_bar, bars)
            chosen, cap_stats = apply_busy_lead_velocity_cap(chosen, notes, lb_vels, bars)
            e_report["velocity_model_stats"] = {"busy_lead_cap": cap_stats}
        if guitar_articulation == "tab_pick_v1":
            from .guitar_performance_v1 import apply_rhythm_guitar_performance_v1
            chosen, perf_report = apply_rhythm_guitar_performance_v1(
                chosen, tiers=e_report.get("tiers", ["mid"] * bars), tempo=tempo, bars=bars,
            )
            e_report["guitar_performance_v1"] = perf_report
        edits = {"tiers": e_report.get("tiers", []), "E": {k: v for k, v in e_report.items() if k != "tiers"}}
        cb.write_articulated_notes_midi(path, chosen, tempo, bars=bars, programs=programs, pitch_curves=pitch_curves)
    else:
        versions, edits = sa.build_versions(
            a_notes, chords, levels, flat, lead_bars, style, bars,
            full_song=full_song, counts=counts, rests=rests,
            solo_notes=solo_notes, solo_window=solo_window,
        )
        chosen = versions[mode]
        sa.write_notes_midi(path, chosen, tempo, bars=bars, programs=programs)
    if preserve_source_lead and source is not None:
        sa.preserve_source_lead_and_tempo(path, source, lead_key, start_bar, bars, tempo_override=tempo_override)
    counts_by_role = {role: sum(1 for n in chosen if n.role == role)
                      for role in ("lead", "bass", "rhythm", "drums", "harmony_color", "guitar_feature")
                      if (role not in ("guitar_feature", "harmony_color")) or any(n.role == role for n in chosen)}
    return {"style": style, "tempo": tempo, "bars": bars, "start_bar": start_bar,
            "arrangement_mode": mode, "guitar_articulation": guitar_articulation,
            "section_energy_mode": section_energy_mode,
            "silent_reranker_v7": silent_reranker_info,
            "harmony_color_mode": harmony_color_mode,
            "full_song": full_song, "preserve_source_lead": preserve_source_lead,
            "solo_window_one_based": list(solo_window) if solo_window else None,
            "solo_notes": len(solo_notes), "silent_slots": len(rests),
            "learned_groove": model.conditioned,
            "weights_loaded": ["band_planner"],
            "character_groove_loaded": False,
            "arrangement_density_loaded": False,
            "notes_by_role": counts_by_role,
            "confident_source_chord_slots": sum(c is not None for c in chords),
            "source_bar_activity": counts.tolist(), "source_activity_flat": flat,
            "tiers": edits["tiers"], "edits": edits[mode],
            "chords": [f"{PITCH_NAMES[root]} {QUALITY[quality]}" for root, quality in (CHORDS[k] for k in harmony)]}


def write_character_cover(path, model, adapter, source, parts, lead_key, notes, bars, tempo, style,
                          *, tempo_override=None, use_markers=True, energy_profile=None, performance=False,
                          guitar_expression=None, riff_model=None, vibrato_profile=None,
                          bass_attack_table=None, tab_sequence=None, phrase_guitar=None,
                          motif_continuation=None):
    slots = bars * 16 // STEPS
    profile = source_profile(parts, notes, slots, source, lead_key)
    if energy_profile is not None:
        if energy_profile.shape != profile.shape:
            raise ValueError("Source audio activity must match the arrangement grid")
        profile = (0.55 * energy_profile + 0.45 * profile).astype(np.float32)
    observed = source_harmony(source, parts, lead_key, slots, use_markers=use_markers)
    harmony, groove = plan(model, notes, bars, style, adapter=adapter, profile=profile)
    for slot, chord in enumerate(observed):
        if chord:
            harmony[slot] = chord.planner_id
    rests = silent_slots(parts, slots)
    repeated = []
    riff_slots = set()
    if performance:
        from .performance import repeat_riff_patterns
        if riff_model is not None and model.groove_thresholds is not None:
            from .riff import PHRASE_SLOTS, apply_riff

            groove, repeated = apply_riff(riff_model, notes, harmony, groove, profile, rests,
                                          style, model.groove_thresholds)
            for entry in repeated:
                for bar in (entry["bar"], entry["returns_to_bar"]):
                    first = (bar-1)*2
                    riff_slots.update(range(first, first+PHRASE_SLOTS))
        if not riff_slots:
            groove, repeated = repeat_riff_patterns(notes, harmony, profile, groove, rests)
    roles = arrange(notes, harmony, groove, style, thresholds=model.groove_thresholds,
                    source_chords=observed, rests=rests, riff_slots=riff_slots)
    guitar_bass_slots = 0
    bass_attacks_removed = 0
    if riff_slots and bass_attack_table is not None:
        adapted = arrange(notes, harmony, groove, style, thresholds=model.groove_thresholds,
                          source_chords=observed, rests=rests, riff_slots=riff_slots,
                          bass_attack_table=bass_attack_table)
        original_attacks = {(event.bar, event.pos) for event in roles["bass"]}
        revised_attacks = {(event.bar, event.pos) for event in adapted["bass"]}
        guitar_bass_slots = len(revised_attacks-original_attacks)
        bass_attacks_removed = len(original_attacks-revised_attacks)
        roles = adapted
    if performance:
        from .performance import accent_transitions

        roles["drums"], transitions = accent_transitions(roles["drums"], profile, repeated, rests)
    programs = {**PROGRAMS, "rhythm": 30 if style == "metal" else 29}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_midi(path, roles, tempo, bars=bars, programs=programs)
    preserve_midi_expression(path, source, lead_key, bars, profile, tempo_override)
    metadata = {"style": style, "tempo": tempo, "bars": bars,
            "notes_by_role": {role: len(events) for role, events in roles.items()},
            "bass_attacks_retimed": guitar_bass_slots,
            "bass_attacks_removed": bass_attacks_removed,
            "harmony": [{"root": chord.root, "intervals": chord.tones, "bass": chord.bass, "source": chord.origin}
                        if chord else {"root": CHORDS[harmony[i]][0], "intervals": CHORD_STEPS[CHORDS[harmony[i]][1]],
                                       "bass": CHORDS[harmony[i]][0], "source": "model"}
                        for i, chord in enumerate(observed)],
            "bar_activity": profile[::2, 0].tolist()}
    if performance:
        from .performance import produce_guitars

        metadata["riff_returns"] = repeated
        metadata["drum_transitions"] = transitions
        metadata["guitar_performance"] = produce_guitars(path, metadata["harmony"], style, bars,
                                                        notes, profile, rests, guitar_expression,
                                                        riff_slots=riff_slots, riff_returns=repeated,
                                                        vibrato_profile=vibrato_profile, tab_sequence=tab_sequence,
                                                        phrase_guitar=phrase_guitar,
                                                        motif_continuation=motif_continuation)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi", type=Path)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=DEFAULT_PLANNER_CHECKPOINT,
                        help="Band planner checkpoint (default: models/symbolic-cover/band_planner.pt)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--style", choices=("rock", "metal"), default="rock")
    parser.add_argument("--arrangement-mode", choices=("A", "B", "C", "D", "E", "E2"), default="A",
                        help="A: baseline; B: +harmony; C: +activity; D: B+C; E: cohesive riff/lock; E2: multi-cue sections + 6-cell riff + lead-aware")
    parser.add_argument("--full-song", action="store_true",
                        help="Use full-song section contrast, silent-slot masking, and transition-gated fills")
    parser.add_argument("--add-solo", action="store_true",
                        help="Compose a 4-bar lead guitar solo in an existing silent-lead gap (modes D/E/E2)")
    parser.add_argument("--solo-mode", choices=("legacy", "phrased", "melodic_v2"), default="legacy",
                        help="legacy: original solo; phrased: v1 phrased solo; melodic_v2: motif-adapted phrasing + short-gap answer")
    parser.add_argument("--riff-selector-checkpoint", type=Path, help="Optional trained RiffCellSelector checkpoint for mode E2")
    parser.add_argument("--riff-selector-scope", choices=("all", "phrase_endings"), default="all",
                        help="all: learned model picks cell + ending; phrase_endings: rule keeps riff core, model picks 4th-bar endings only")
    parser.add_argument("--preserve-source-lead", action="store_true",
                        help="Preserve exact source lead note velocities/durations and full source tempo map")
    parser.add_argument("--lead-track", type=int, help="Zero-based MIDI track index")
    parser.add_argument("--start-bar", type=int, default=1, help="One-based starting bar for excerpt generation")
    parser.add_argument("--bars", type=int, help="Optional maximum number of four-beat bars")
    parser.add_argument("--tempo", type=int)
    parser.add_argument("--character-checkpoint", type=Path, help="Use the source-conditioned rhythm adapter")
    parser.add_argument("--ignore-chord-markers", action="store_true", help="Estimate harmony from source notes")
    parser.add_argument("--performance", action="store_true", help="Shape riff returns and guitar articulations")
    args = parser.parse_args()
    if args.bars is not None and args.bars < 1:
        parser.error("--bars must be positive")
    if args.start_bar < 1:
        parser.error("--start-bar must be >= 1")
    if args.character_checkpoint is not None and args.arrangement_mode != "A":
        parser.error("--arrangement-mode B/C/D uses only band_planner and cannot be combined with --character-checkpoint")
    if args.character_checkpoint is not None and args.start_bar != 1:
        parser.error("--start-bar is not supported with --character-checkpoint")
    if not args.midi.is_file():
        parser.error(f"Input MIDI not found: {args.midi}")
    if not args.checkpoint.is_file():
        parser.error(f"Planner checkpoint not found: {args.checkpoint}")
    parts = read_parts(args.midi.read_bytes())
    lead_key = select_lead_key(parts, args.lead_track)
    all_lead = monophonic(parts[lead_key])
    start_step = (args.start_bar - 1) * 16
    extent = ([event for track in parts.values() for event in track]
              if args.character_checkpoint is not None or args.full_song else all_lead)
    total_bars = ceil(max(pos + duration for pos, _, duration in extent) / 16)
    available_bars = total_bars - (args.start_bar - 1)
    if available_bars < 1:
        parser.error("--start-bar is past the end of the MIDI")
    bars = min(args.bars, available_bars) if args.bars is not None else available_bars
    end_step = start_step + bars * 16
    notes = [(pos - start_step, pitch, min(duration, end_step - pos))
             for pos, pitch, duration in all_lead if start_step <= pos < end_step]
    if not notes:
        parser.error("The requested excerpt contains no melody notes")
    source = MidiFile(args.midi)
    tempo = args.tempo if args.tempo is not None else next(
        (round(tempo2bpm(msg.tempo)) for msg in source.merged_track if msg.type == "set_tempo"), 120)
    if not 30 <= tempo <= 300:
        parser.error("Tempo must be between 30 and 300 BPM")
    model = load_planner(args.checkpoint)
    if args.character_checkpoint is None:
        if args.performance:
            parser.error("--performance requires --character-checkpoint")
        if args.arrangement_mode == "A":
            metadata = write_source_aware_cover(
                args.out, model, source, parts, lead_key, notes, bars, tempo, args.style,
                mode="A", start_bar=args.start_bar, preserve_source_lead=args.preserve_source_lead,
                tempo_override=args.tempo,
            )
            metadata["start_bar"] = args.start_bar
            metadata["weights_loaded"] = ["band_planner"]
        else:
            metadata = write_source_aware_cover(
                args.out, model, source, parts, lead_key, notes, bars, tempo, args.style,
                mode=args.arrangement_mode, start_bar=args.start_bar,
                use_markers=not args.ignore_chord_markers, full_song=args.full_song,
                add_solo=args.add_solo, solo_mode=args.solo_mode,
                preserve_source_lead=args.preserve_source_lead,
                tempo_override=args.tempo,
                riff_selector_checkpoint=args.riff_selector_checkpoint,
                riff_selector_scope=args.riff_selector_scope,
            )
    else:
        adapter = load_character_adapter(args.character_checkpoint)
        metadata = write_character_cover(args.out, model, adapter, source, parts, lead_key,
                                         notes, bars, tempo, args.style, tempo_override=args.tempo,
                                         use_markers=not args.ignore_chord_markers, performance=args.performance)
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(f"{args.out}: mode={args.arrangement_mode}, {bars} bars, {metadata['notes_by_role']}")


if __name__ == "__main__":
    main()
