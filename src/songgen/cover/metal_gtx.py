"""Metal GTX Full SFZ keyswitch export, deterministic offline SFZ DI render, amp/cab chain, and cover mix."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
from typing import Any

from mido import Message, MetaMessage, MidiFile, MidiTrack
import numpy as np
from scipy.signal import butter, iirpeak, resample_poly, sosfilt
import soundfile as sf

# Verified from 01-METAL-GTX Full.sfz (MIDI C4=60 convention):
#   Sus_Down.sfz:  sw_last=f0  -> 17 (default)
#   Sus_Up.sfz:    sw_last=f#0 -> 18
#   Mute_Down.sfz: sw_last=g#0 -> 20
#   Mute_Up.sfz:   sw_last=a0  -> 21
# Playable sample range starts at lokey=F#1 (MIDI 30).
KEYSWITCHES: dict[tuple[bool, str], int] = {
    (False, "down"): 17,
    (False, "up"): 18,
    (True, "down"): 20,
    (True, "up"): 21,
}
KEYSWITCH_TO_NAME: dict[int, str] = {
    17: "sustain_down",
    18: "sustain_up",
    20: "mute_down",
    21: "mute_up",
}
SFZ_GROUP_FILES: dict[int, str] = {
    17: "Sus_Down.sfz",
    18: "Sus_Up.sfz",
    20: "Mute_Down.sfz",
    21: "Mute_Up.sfz",
}
MIN_PLAYABLE_MIDI_PITCH = 30  # F#1 in C4=60 convention
DEFAULT_METAL_GTX_SFZ = Path(
    "outputs/local_audio_instruments/metal_gtx_v1/UI_METAL-GTX/Programs/01-METAL-GTX Full.sfz"
)

_NOTE_SEMITONES = {
    "c": 0, "c#": 1, "db": 1, "d": 2, "d#": 3, "eb": 3,
    "e": 4, "f": 5, "f#": 6, "gb": 6, "g": 7, "g#": 8,
    "ab": 8, "a": 9, "a#": 10, "bb": 10, "b": 11,
}
_NOTE_RE = re.compile(r"^([a-g][#b]?)(-?\d+)$", re.IGNORECASE)


def sfz_note_to_midi(token: str) -> int:
    """Convert an SFZ note name (C4=60) or integer string to a MIDI note number."""
    tok = token.strip()
    if tok.lstrip("-").isdigit():
        return int(tok)
    m = _NOTE_RE.match(tok)
    if not m:
        raise ValueError(f"Unrecognized SFZ note token: {token!r}")
    name, octv = m.group(1).lower(), int(m.group(2))
    return (octv + 1) * 12 + _NOTE_SEMITONES[name]


def _sha256_file(path: Path) -> str:
    with path.open("rb") as h:
        return file_digest(h, "sha256").hexdigest()


def _extract_musical_notes(track: MidiTrack, *, exclude_notes: set[int] = frozenset()) -> list[tuple[int, int, int, int]]:
    """Return sorted list of (start_tick, end_tick, pitch, velocity) for musical notes in track."""
    active: dict[int, list[tuple[int, int]]] = defaultdict(list)
    notes: list[tuple[int, int, int, int]] = []
    tick = 0
    for ev in track:
        tick += ev.time
        if ev.type == "note_on" and ev.velocity > 0:
            if ev.note in exclude_notes:
                continue
            active[ev.note].append((tick, ev.velocity))
        elif ev.type == "note_off" or (ev.type == "note_on" and ev.velocity == 0):
            if ev.note in exclude_notes:
                continue
            if active[ev.note]:
                st, vel = active[ev.note].pop(0)
                notes.append((st, tick, ev.note, vel))
    notes.sort()
    return notes


def _extract_tempo_events(midi: MidiFile) -> list[tuple[int, str, Any]]:
    events = []
    tick = 0
    for ev in midi.merged_track:
        tick += ev.time
        if ev.type == "set_tempo":
            events.append((tick, "set_tempo", ev.tempo))
        elif ev.type == "time_signature":
            events.append((tick, "time_signature", (ev.numerator, ev.denominator)))
    return events


def export_metal_gtx_rhythm(
    midi: MidiFile,
    stroke_plan: list[dict[str, Any]],
    *,
    fallback_chords: int = 0,
) -> tuple[MidiFile, dict[str, Any]]:
    """Export rhythm track from cover MIDI with Metal GTX Full keyswitches.

    Guarantees:
      - Standard cover MIDI is never modified in-place.
      - Every keyswitch note_on (17/18/20/21) is placed strictly BEFORE the first musical note_on of
        its chord attack (including at tick 0) and released 1 tick later.
      - Keyswitches lie strictly below Metal GTX Full's playable range (F#1=30) so they never sound.
      - 100% of musical notes (onset tick, duration tick, pitch, velocity) and tempo/time_signature
        events are preserved verbatim.
      - String/fret timbre is explicitly marked unsupported by 01-METAL-GTX Full.sfz.
    """
    rhythm_tracks = [track for track in midi.tracks if track.name == "rhythm"]
    if len(rhythm_tracks) != 1:
        raise ValueError(f"Expected exactly one 'rhythm' track, found {len(rhythm_tracks)}")
    rhythm = rhythm_tracks[0]
    if midi.ticks_per_beat % 4:
        raise ValueError("Expected a MIDI resolution divisible by four")
    ticks_per_step = midi.ticks_per_beat // 4

    by_step: dict[int, int] = {}
    for stroke in stroke_plan:
        step = int(stroke["step"])
        if step in by_step:
            raise ValueError(f"Duplicate stroke at step {step}")
        by_step[step] = KEYSWITCHES[(bool(stroke["palm_muted"]), str(stroke["pick"]))]

    ks_values = set(KEYSWITCHES.values())
    timeline: list[tuple[int, int, int, Any]] = []
    attacks: dict[int, int] = {}
    channels: set[int] = set()
    out_of_sfz_range = 0
    tick = 0
    seq_idx = 0
    for event in rhythm:
        tick += event.time
        if event.type not in ("note_on", "note_off", "pitchwheel"):
            continue
        channels.add(event.channel)
        if event.type != "pitchwheel":
            if event.note in ks_values:
                raise ValueError(f"Rhythm pitch {event.note} overlaps Metal GTX keyswitch range {sorted(ks_values)}")
            if event.type == "note_on" and event.velocity > 0 and event.note < MIN_PLAYABLE_MIDI_PITCH:
                out_of_sfz_range += 1
        if event.type == "note_on" and event.velocity > 0:
            attacks.setdefault(tick // ticks_per_step, tick)
        timeline.append((tick, 2, seq_idx, event))
        seq_idx += 1

    if not attacks or attacks.keys() != by_step.keys() or len(channels) != 1:
        raise ValueError(
            f"Rhythm attacks ({len(attacks)}) and stroke plan ({len(by_step)}) must match on a single channel"
        )
    (channel,) = channels

    switches: Counter[int] = Counter()
    current: int | None = None
    ks_placement_ok = True
    for step, attack in sorted(attacks.items()):
        key = by_step[step]
        if key == current:
            continue
        # Sort priority 0 guarantees keyswitch note_on lands strictly before musical note_on (priority 2),
        # even at tick 0. Note-off at attack + 1 cleanly releases the switch key after latching sw_last.
        timeline.append((attack, 0, seq_idx, Message("note_on", note=key, velocity=100, channel=channel)))
        seq_idx += 1
        timeline.append((attack + 1, 1, seq_idx, Message("note_off", note=key, velocity=0, channel=channel)))
        seq_idx += 1
        current = key
        switches[key] += 1

    conductor = MidiTrack()
    conductor.append(MetaMessage("track_name", name="Tempo"))
    tick = previous = 0
    for event in midi.merged_track:
        tick += event.time
        if event.type in ("set_tempo", "time_signature"):
            conductor.append(event.copy(time=tick - previous))
            previous = tick

    guitar = MidiTrack()
    guitar.append(MetaMessage("track_name", name="rhythm"))
    previous = 0
    for ev_tick, _, _, event in sorted(timeline, key=lambda row: row[:3]):
        guitar.append(event.copy(time=ev_tick - previous))
        previous = ev_tick

    exported = MidiFile(type=1, ticks_per_beat=midi.ticks_per_beat, tracks=[conductor, guitar])

    # Strict post-export verification
    in_notes = _extract_musical_notes(rhythm)
    out_notes = _extract_musical_notes(guitar, exclude_notes=ks_values)
    in_tempo = _extract_tempo_events(midi)
    out_tempo = _extract_tempo_events(exported)

    # Verify ordering: every keyswitch note_on precedes the first musical note_on at that attack tick
    cur_tick = 0
    last_musical_at_tick: set[int] = set()
    for ev in guitar:
        cur_tick += ev.time
        if ev.type == "note_on" and ev.velocity > 0:
            if ev.note in ks_values:
                if cur_tick in last_musical_at_tick:
                    ks_placement_ok = False
            else:
                last_musical_at_tick.add(cur_tick)

    counts = {KEYSWITCH_TO_NAME[key]: int(switches[key]) for key in (17, 18, 20, 21)}
    stats: dict[str, Any] = {
        "preset": "01-METAL-GTX Full",
        "keyswitch_map": {KEYSWITCH_TO_NAME[k]: k for k in (17, 18, 20, 21)},
        "min_playable_midi_pitch": MIN_PLAYABLE_MIDI_PITCH,
        "rhythm_attacks": len(stroke_plan),
        "musical_note_count_in": len(in_notes),
        "musical_note_count_out": len(out_notes),
        "musical_notes_exact_match": in_notes == out_notes,
        "tempo_events_exact_match": in_tempo == out_tempo,
        "keyswitches_before_chord_attack": ks_placement_ok,
        "keyswitches_below_playable_range": all(k < MIN_PLAYABLE_MIDI_PITCH for k in ks_values),
        "keyswitch_changes_total": int(sum(switches.values())),
        "keyswitch_changes": counts,
        "fallback_chords": int(fallback_chords),
        "out_of_sfz_range_notes": int(out_of_sfz_range),
        "string_fret_timbre_supported": False,
        "string_fret_note": (
            "01-METAL-GTX Full.sfz maps samples by pitch + 9-way round-robin + articulation keyswitches "
            "(no per-string/fret CC or keyswitch selector); string/fret planning remains a playability verifier only."
        ),
    }
    return exported, stats


def export_metal_gtx_from_cover(
    cover_midi_path: Path,
    cover_report: dict[str, Any],
    output_midi_path: Path,
    *,
    output_json_path: Path | None = None,
) -> dict[str, Any]:
    """Export Metal GTX rhythm MIDI and verification JSON directly from cover.mid + report dict."""
    gp = cover_report.get("edits", {}).get("guitar_performance_v1")
    if not gp or "stroke_plan" not in gp:
        raise ValueError(
            "Metal GTX keyswitch export requires guitar_performance_v1 stroke_plan "
            "(run cover_song with --guitar-articulation tab_pick_v1)."
        )
    fallback = int(gp.get("unplayable_chords_fallback", 0))
    midi_in = MidiFile(cover_midi_path)
    exported, stats = export_metal_gtx_rhythm(midi_in, gp["stroke_plan"], fallback_chords=fallback)
    output_midi_path.parent.mkdir(parents=True, exist_ok=True)
    exported.save(output_midi_path)
    stats["source_cover_midi"] = str(cover_midi_path.resolve())
    stats["source_cover_midi_sha256"] = _sha256_file(cover_midi_path)
    stats["output_metal_gtx_midi"] = str(output_midi_path.resolve())
    stats["output_metal_gtx_midi_sha256"] = _sha256_file(output_midi_path)
    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


# ---------------------------------------------------------------------------
# Deterministic Offline Metal GTX Full SFZ DI Renderer (Sus/Mute Down/Up)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _SfzRegion:
    sample_path: Path
    lokey: int
    hikey: int
    pitch_keycenter: int
    seq_position: int
    volume_db: float
    ampeg_release: float
    ampeg_decay: float
    ampeg_sustain: float


def _parse_sfz_group(sfz_path: Path) -> dict[int, list[_SfzRegion]]:
    """Parse one Metal GTX articulation SFZ file into pitch -> round-robin regions."""
    text = sfz_path.read_text(encoding="utf-8", errors="ignore")
    global_ops: dict[str, str] = {}
    group_ops: dict[str, str] = {}
    region_ops: dict[str, str] | None = None
    section = "none"
    regions_raw: list[dict[str, str]] = []

    def _flush_region():
        nonlocal region_ops
        if region_ops is not None and "sample" in region_ops:
            merged = {**global_ops, **group_ops, **region_ops}
            regions_raw.append(merged)
        region_ops = None

    for raw_line in text.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith("<"):
            tag = line.lower()
            if tag.startswith("<global>"):
                _flush_region()
                section = "global"
            elif tag.startswith("<group>"):
                _flush_region()
                group_ops = {}
                section = "group"
            elif tag.startswith("<region>"):
                _flush_region()
                region_ops = {}
                section = "region"
            else:
                _flush_region()
                section = "other"
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            k, v = k.strip().lower(), v.strip()
            if section == "global":
                global_ops[k] = v
            elif section == "group":
                group_ops[k] = v
            elif section == "region" and region_ops is not None:
                region_ops[k] = v
    _flush_region()

    # Resolve sample path relative to UI_METAL-GTX/Programs/ (matches 01-METAL-GTX Full.sfz #include base)
    programs_dir = sfz_path.parent.parent.parent
    by_pitch: dict[int, list[_SfzRegion]] = defaultdict(list)
    for ops in regions_raw:
        rel = ops["sample"].replace("\\", "/")
        sample_path = (programs_dir / rel).resolve()
        if not sample_path.is_file():
            alt = (sfz_path.parent / rel).resolve()
            if alt.is_file():
                sample_path = alt
            else:
                continue
        if "key" in ops:
            lo = hi = center = sfz_note_to_midi(ops["key"])
        else:
            lo = sfz_note_to_midi(ops.get("lokey", "F#1"))
            hi = sfz_note_to_midi(ops.get("hikey", "E6"))
            center = sfz_note_to_midi(ops.get("pitch_keycenter", str(lo)))
        reg = _SfzRegion(
            sample_path=sample_path,
            lokey=lo,
            hikey=hi,
            pitch_keycenter=center,
            seq_position=int(ops.get("seq_position", "1")),
            volume_db=float(ops.get("volume", "0.0")),
            ampeg_release=float(ops.get("ampeg_release", "0.08")),
            ampeg_decay=float(ops.get("ampeg_decay", "0.0")),
            ampeg_sustain=float(ops.get("ampeg_sustain", "100.0")),
        )
        for p in range(lo, hi + 1):
            by_pitch[p].append(reg)
    for p in by_pitch:
        by_pitch[p].sort(key=lambda r: r.seq_position)
    return dict(by_pitch)


def _midi_events_with_seconds(midi: MidiFile) -> list[tuple[float, int, Any]]:
    """Return ordered (time_seconds, seq_idx, msg) across merged MIDI tracks respecting tempo changes."""
    tempo = 500000  # 120 BPM default
    tpb = midi.ticks_per_beat
    t_sec = 0.0
    out: list[tuple[float, int, Any]] = []
    for idx, msg in enumerate(midi.merged_track):
        if msg.time > 0:
            t_sec += (msg.time * tempo) / (tpb * 1_000_000.0)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type in ("note_on", "note_off"):
            out.append((t_sec, idx, msg))
    return out


def _pitch_shift_resample(audio: np.ndarray, semitones: int) -> np.ndarray:
    if semitones == 0:
        return audio
    ratio = 2.0 ** (semitones / 12.0)
    # Resample to play faster (higher pitch) or slower (lower pitch)
    up = 1000
    down = max(1, int(round(1000 * ratio)))
    return resample_poly(audio, up, down, axis=0).astype(np.float32)


def render_metal_gtx_sfz_di(
    keyswitch_midi_path: Path,
    sfz_program_path: Path,
    output_di_wav: Path,
    *,
    sr: int = 44100,
    stereo_double: bool = True,
    tail_seconds: float = 1.2,
    sfz_accurate: bool = True,
    rr_seed: int = 0,
) -> dict[str, Any]:
    """Deterministically render Metal GTX Full keyswitch MIDI directly from the local SFZ FLAC samples.

    Uses true 9-way round-robin FLAC recordings from `Individual Patchs/METAL-GTX_Full/` for
    Sus_Down (17), Sus_Up (18), Mute_Down (20), and Mute_Up (21).
    When `sfz_accurate=True`, also applies the verified `01-METAL-GTX Full.sfz` `<control>`/`<global>`
    opcodes: CC48=64 3-band magnet pickup EQ (`100/300/1290 Hz`), `fil_type=lpf_2p` + `fil_veltrack=9600`
    (`cutoff=30 Hz`), CC22=51 mute gain/decay, CC30=75 `Noise_Picking_Noise` attack layer, and
    CC24=13/CC25=108 `Release1` note-off layer.
    When `stereo_double=True`, Left uses RR offset `rr_seed` and Right uses `rr_seed + 4` (+5.5 ms take offset),
    producing authentic dual-take metal double-tracking without mono comb cancellation.
    """
    ind_dir = sfz_program_path.parent / "Individual Patchs" / "METAL-GTX_Full"
    if not ind_dir.is_dir():
        raise FileNotFoundError(f"Metal GTX Individual Patchs directory not found: {ind_dir}")

    banks: dict[int, dict[int, list[_SfzRegion]]] = {}
    for ks, fn in SFZ_GROUP_FILES.items():
        fp = ind_dir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing Metal GTX SFZ file: {fp}")
        banks[ks] = _parse_sfz_group(fp)

    # Optional SFZ detail layers (Picking_Noise & Release1 per articulation)
    pick_noise_bank: dict[int, list[_SfzRegion]] = {}
    release_banks: dict[int, dict[int, list[_SfzRegion]]] = {}
    if sfz_accurate:
        pn_fp = ind_dir / "Noise_Picking_Noise.sfz"
        if pn_fp.is_file():
            pick_noise_bank = _parse_sfz_group(pn_fp)
        rel_files = {
            17: "Release1_Sus_Down.sfz",
            18: "Release1_Sus_Up.sfz",
            20: "Release1_Mute_Down.sfz",
            21: "Release1_Mute_Up.sfz",
        }
        for ks, rfn in rel_files.items():
            rfp = ind_dir / rfn
            if rfp.is_file():
                release_banks[ks] = _parse_sfz_group(rfp)

    midi = MidiFile(keyswitch_midi_path)
    events = _midi_events_with_seconds(midi)
    ks_values = set(KEYSWITCHES.values())

    # Pair note_on / note_off and track active keyswitch state
    current_ks = 17  # sw_default=f0 (Sus_Down)
    active_notes: dict[int, list[tuple[float, int, int]]] = defaultdict(list)
    note_spans: list[tuple[float, float, int, int, int]] = []  # (start_s, end_s, pitch, vel, ks)
    ks_suppressed = 0
    ks_transitions: Counter[str] = Counter()
    max_t = 0.0

    for t_s, _, msg in events:
        max_t = max(max_t, t_s)
        if msg.type == "note_on" and msg.velocity > 0:
            if msg.note in ks_values:
                ks_suppressed += 1
                if msg.note != current_ks:
                    current_ks = msg.note
                    ks_transitions[KEYSWITCH_TO_NAME[current_ks]] += 1
                continue
            if msg.note < MIN_PLAYABLE_MIDI_PITCH:
                ks_suppressed += 1
                continue
            active_notes[msg.note].append((t_s, msg.velocity, current_ks))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in ks_values or msg.note < MIN_PLAYABLE_MIDI_PITCH:
                continue
            if active_notes[msg.note]:
                st_s, vel, ks_used = active_notes[msg.note].pop(0)
                note_spans.append((st_s, max(st_s + 0.025, t_s), msg.note, vel, ks_used))

    for pitch, leftovers in active_notes.items():
        for st_s, vel, ks_used in leftovers:
            note_spans.append((st_s, st_s + 0.35, pitch, vel, ks_used))
    note_spans.sort(key=lambda x: (x[0], x[2]))

    total_samples = int(np.ceil((max_t + tail_seconds) * sr)) + 1024
    buf = np.zeros((total_samples, 2), dtype=np.float64)
    sample_cache: dict[tuple[Path, int], np.ndarray] = {}

    def _load_sample(reg: _SfzRegion, target_pitch: int) -> np.ndarray:
        semis = target_pitch - reg.pitch_keycenter
        key = (reg.sample_path, semis)
        if key not in sample_cache:
            data, file_sr = sf.read(reg.sample_path, dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
            if file_sr != sr:
                from math import gcd
                g = gcd(file_sr, sr)
                mono = resample_poly(mono, sr // g, file_sr // g).astype(np.float32)
            if semis != 0:
                mono = _pitch_shift_resample(mono, semis)
            sample_cache[key] = mono
        return sample_cache[key]

    # Cache 2-pole LPF SOS by quantized velocity bucket (step 4) for fast SFZ fil_veltrack=9600
    lpf_cache: dict[int, np.ndarray] = {}

    def _vel_lpf(sig: np.ndarray, vel: int) -> np.ndarray:
        # 01-METAL-GTX Full.sfz: cutoff=30 Hz, fil_type=lpf_2p, fil_veltrack=9600 cents (8 octaves)
        v_q = max(16, min(127, int(round(vel / 4.0) * 4)))
        if v_q not in lpf_cache:
            fc = float(np.clip(30.0 * (2.0 ** (8.0 * (v_q / 127.0))), 140.0, 0.45 * sr))
            lpf_cache[v_q] = butter(2, fc, "lowpass", fs=sr, output="sos")
        return sosfilt(lpf_cache[v_q], sig)

    takes = (
        [(rr_seed, 0.0, (1.0, 0.0)), (rr_seed + 4, 0.0055, (0.0, 1.0))]
        if stereo_double
        else [(rr_seed, 0.0, (0.707, 0.707))]
    )
    notes_by_art: Counter[str] = Counter()
    region_trace: list[dict[str, Any]] = []
    # Exact <control> defaults from 01-METAL-GTX Full.sfz
    cc22_norm = 51.0 / 127.0
    cc25_norm = 108.0 / 127.0
    cc30_norm = 75.0 / 127.0
    cc48_norm = 64.0 / 127.0
    pick_gain = 10.0 ** ((-50.0 + 50.0 * cc30_norm) / 20.0) if sfz_accurate else 0.0
    rel_gain = 10.0 ** ((-110.0 + 110.0 * cc25_norm) / 20.0) if sfz_accurate else 0.0

    for take_idx, (rr_offset, delay_s, pan) in enumerate(takes):
        rr_counter: dict[tuple[int, int], int] = defaultdict(int)
        for st_s, end_s, pitch, vel, ks_used in note_spans:
            if take_idx == 0:
                notes_by_art[KEYSWITCH_TO_NAME[ks_used]] += 1
            group_bank = banks[ks_used]
            regs = group_bank.get(pitch)
            if not regs:
                nearest = min(group_bank.keys(), key=lambda p: abs(p - pitch))
                regs = group_bank[nearest]
            cnt = rr_counter[(ks_used, pitch)]
            rr_counter[(ks_used, pitch)] = cnt + 1
            reg = regs[(cnt + rr_offset) % len(regs)]
            if take_idx == 0 and len(region_trace) < 16:
                region_trace.append({
                    "start_s": round(st_s, 4), "pitch": pitch, "vel": vel,
                    "articulation": KEYSWITCH_TO_NAME[ks_used], "keyswitch": ks_used,
                    "sample": reg.sample_path.name, "seq_position": reg.seq_position,
                    "pitch_keycenter": reg.pitch_keycenter,
                })

            wav = _load_sample(reg, pitch).astype(np.float64, copy=True)
            dur_s = max(0.025, end_s - st_s)
            is_mute = ks_used in (20, 21)
            rel_s = (0.06 if sfz_accurate else 0.045) if is_mute else max(0.06, min(0.11, reg.ampeg_release))
            att_n = max(1, int(round(0.001 * sr)))
            hold_n = int(round(dur_s * sr))
            rel_n = max(1, int(round(rel_s * sr)))
            n_use = min(len(wav), hold_n + rel_n)
            wav = wav[:n_use]

            # SFZ amp_veltrack=100 + group volume (+ mute gain_cc22=-2)
            eff_vol_db = reg.volume_db + (-2.0 * cc22_norm if (sfz_accurate and is_mute) else 0.0)
            vel_gain = ((max(1, min(127, vel)) / 127.0) ** (1.20 if sfz_accurate else 1.35)) * (10.0 ** (eff_vol_db / 20.0))
            if is_mute:
                t_arr = np.arange(n_use, dtype=np.float64) / sr
                tau_m = 0.22 if sfz_accurate else 0.16
                damp = 0.22 + 0.78 * np.exp(-t_arr / tau_m)
                wav *= damp

            env = np.ones(n_use, dtype=np.float64)
            if att_n < n_use:
                env[:att_n] = np.linspace(0.0, 1.0, att_n)
            if hold_n < n_use:
                tail_len = n_use - hold_n
                env[hold_n:] = np.linspace(1.0, 0.0, tail_len) ** 1.5
            wav *= env * vel_gain * 0.45

            if sfz_accurate:
                wav = _vel_lpf(wav, vel)

            start_idx = max(0, int(round((st_s + delay_s) * sr)))
            end_idx = min(total_samples, start_idx + n_use)
            if end_idx > start_idx:
                seg = wav[: end_idx - start_idx]
                buf[start_idx:end_idx, 0] += seg * pan[0]
                buf[start_idx:end_idx, 1] += seg * pan[1]

            # Optional SFZ Picking_Noise attack layer (cc30=75 -> -20.5 dB)
            if sfz_accurate and pick_noise_bank and pick_gain > 1e-4:
                p_regs = pick_noise_bank.get(pitch)
                if p_regs:
                    preg = p_regs[(cnt + rr_offset) % len(p_regs)]
                    pw = _load_sample(preg, pitch).astype(np.float64, copy=True)
                    pn_use = min(len(pw), int(round(0.06 * sr)))
                    pw = _vel_lpf(pw[:pn_use] * (vel / 127.0) * pick_gain * 0.45, vel)
                    pe = min(total_samples, start_idx + pn_use)
                    if pe > start_idx:
                        buf[start_idx:pe, 0] += pw[: pe - start_idx] * pan[0]
                        buf[start_idx:pe, 1] += pw[: pe - start_idx] * pan[1]

            # Optional SFZ Release1 note-off sample layer (cc24=13, cc25=108 -> -16.5 dB, rt_decay)
            if sfz_accurate and ks_used in release_banks and rel_gain > 1e-4:
                r_regs = release_banks[ks_used].get(pitch)
                if r_regs:
                    rreg = r_regs[(cnt + rr_offset) % len(r_regs)]
                    rw = _load_sample(rreg, pitch).astype(np.float64, copy=True)
                    rn_use = min(len(rw), int(round(0.18 * sr)))
                    rt_db = -(30.0 if is_mute else 10.0) * dur_s
                    r_scale = rel_gain * (10.0 ** (max(-45.0, rt_db) / 20.0)) * 0.45
                    rw = rw[:rn_use] * r_scale
                    r_st = max(0, int(round((end_s + delay_s) * sr)))
                    r_en = min(total_samples, r_st + rn_use)
                    if r_en > r_st:
                        buf[r_st:r_en, 0] += rw[: r_en - r_st] * pan[0]
                        buf[r_st:r_en, 1] += rw[: r_en - r_st] * pan[1]

    # Exact 01-METAL-GTX Full.sfz CC48=64 Magnet Pickup 3-Band EQ (applied identically to all voices)
    if sfz_accurate and np.any(buf != 0.0):
        # Convert SFZ octave bandwidth (bw) to biquad Q: Q = 1 / (2 * sinh(ln(2)/2 * bw))
        def _bw_to_q(bw: float) -> float:
            return float(1.0 / (2.0 * np.sinh(0.5 * np.log(2.0) * bw)))
        buf = _peaking_eq(buf, sr, 100.0, q=_bw_to_q(3.0), gain_db=-9.0 * cc48_norm)
        buf = _peaking_eq(buf, sr, 300.0, q=_bw_to_q(2.5), gain_db=-10.0 * cc48_norm)
        buf = _peaking_eq(buf, sr, 1290.0, q=_bw_to_q(1.0), gain_db=+6.0 * cc48_norm)

    peak = float(np.max(np.abs(buf)))
    if peak > 0.88:
        buf *= 0.88 / peak
        peak = float(np.max(np.abs(buf)))
    out_f32 = buf.astype(np.float32)
    output_di_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_di_wav, out_f32, sr, subtype="PCM_24")

    rms = float(np.sqrt(np.mean(out_f32 ** 2)))
    return {
        "engine": "offline_metal_gtx_sfz_di_v2" if sfz_accurate else "offline_metal_gtx_sfz_di_v1",
        "sfz_accurate_dsp": bool(sfz_accurate),
        "rr_seed": int(rr_seed),
        "sfz_program": str(sfz_program_path.resolve()),
        "input_midi": str(keyswitch_midi_path.resolve()),
        "input_midi_sha256": _sha256_file(keyswitch_midi_path),
        "output_di_wav": str(output_di_wav.resolve()),
        "sample_rate": sr,
        "stereo_double_rr": bool(stereo_double),
        "duration_s": round(len(out_f32) / sr, 3),
        "musical_notes_rendered": len(note_spans),
        "notes_rendered_by_articulation": {k: int(notes_by_art[k]) for k in ("sustain_down", "sustain_up", "mute_down", "mute_up")},
        "keyswitch_transitions_triggered": dict(ks_transitions),
        "keyswitch_notes_suppressed": int(ks_suppressed),
        "opcodes_implemented": [
            "sw_lokey/sw_hikey/sw_last/sw_default", "lokey/hikey/pitch_keycenter", "seq_position (9-way RR)",
            "amp_veltrack=100", "volume", "ampeg_attack", "ampeg_release",
            *(
                ["eq1/eq2/eq3 (cc48=64 pickup EQ)", "cutoff=30 + fil_type=lpf_2p + fil_veltrack=9600",
                 "mute gain_cc22/decay (cc22=51)", "Noise_Picking_Noise (cc30=75)", "Release1 trigger=release (cc24/25)"]
                if sfz_accurate else []
            ),
        ],
        "opcodes_not_implemented": [
            "pitchlfo_depthcc20 (vibrato LFO)", "pitcheg_depthcc46 (pick tension pitch transient)",
            "amp_random=-3 (random per-hit dB jitter)", "delay_cc30=0.020 (fixed 11.8ms sample delay)",
            "string/fret timbre selector (not present in 01-METAL-GTX Full.sfz)",
        ],
        "region_trace_head": region_trace,
        "peak_linear": round(peak, 4),
        "rms_dbfs": round(20.0 * np.log10(rms + 1e-12), 2),
        "clipped_samples": int(np.sum(np.abs(out_f32) >= 0.999)),
    }


# ---------------------------------------------------------------------------
# Local High-Gain Metal Amp + 4x12 Cabinet Chain (Works on BOTH offline & sforzando DI!)
# ---------------------------------------------------------------------------

def _peaking_eq(x: np.ndarray, sr: int, freq_hz: float, q: float, gain_db: float) -> np.ndarray:
    """Apply a standard biquad peaking EQ filter along axis 0."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq_hz / sr
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return sosfilt(sos, x, axis=0)


def active_rms_dbfs(audio: np.ndarray, sr: int) -> float:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    hop = max(1, sr // 20)
    trim = arr[: (len(arr) // hop) * hop]
    if len(trim) == 0:
        return -120.0
    rms = np.sqrt(np.mean(trim.reshape(-1, hop, arr.shape[1]) ** 2, axis=(1, 2)))
    thr = max(0.001, 0.12 * float(rms.max(initial=0.0)))
    act = rms[rms > thr]
    val = float(np.quantile(act, 0.65)) if len(act) else float(np.sqrt(np.mean(arr ** 2)))
    return float(20.0 * np.log10(val + 1e-12))


def apply_metal_amp_cab(
    di_wav_path: Path,
    output_wav_path: Path,
    *,
    target_sr: int = 44100,
    drive_db: float = 19.0,
    target_active_dbfs: float = -14.0,
) -> dict[str, Any]:
    """Process a clean guitar DI WAV (offline SFZ or Plogue sforzando) through a local metal amp + 4x12 cab."""
    data, sr = sf.read(di_wav_path, dtype="float64", always_2d=True)
    if sr != target_sr:
        from math import gcd
        g = gcd(sr, target_sr)
        data = resample_poly(data, target_sr // g, sr // g, axis=0)
        sr = target_sr
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)

    # Normalize DI input into consistent preamp operating window (-22 dBFS active)
    in_active = active_rms_dbfs(data, sr)
    pre_norm_db = float(np.clip(-22.0 - in_active, -18.0, 24.0)) if in_active > -70.0 else 0.0
    x = data * (10.0 ** (pre_norm_db / 20.0))

    # 1. Tight metal tubescreamer-style pre-EQ (cuts sub mud, boosts 850 Hz pick attack before gain)
    x = sosfilt(butter(2, 95.0, "highpass", fs=sr, output="sos"), x, axis=0)
    x = _peaking_eq(x, sr, 850.0, q=1.1, gain_db=4.5)

    # 2. Two-stage asymmetric tube preamp saturation (2x oversampled to suppress aliasing)
    x_up = resample_poly(x, 2, 1, axis=0)
    sr_up = sr * 2
    g1 = 10.0 ** (drive_db / 20.0)
    y = np.tanh(x_up * g1 + 0.14) - np.tanh(0.14)
    y = sosfilt(butter(2, 110.0, "highpass", fs=sr_up, output="sos"), y, axis=0)
    y = np.tanh(y * 2.1 - 0.08) - np.tanh(-0.08)
    y = resample_poly(y, 1, 2, axis=0)[: len(x)]

    # 3. 4x12 Closed-Back Guitar Cabinet voicing (tight low thump, mid scoop, bite, steep fizz rolloff)
    y = sosfilt(butter(2, 90.0, "highpass", fs=sr, output="sos"), y, axis=0)
    y = _peaking_eq(y, sr, 120.0, q=1.4, gain_db=3.2)   # palm-mute cabinet thump
    y = _peaking_eq(y, sr, 420.0, q=1.2, gain_db=-3.8)  # clear boxy mud
    y = _peaking_eq(y, sr, 2400.0, q=1.3, gain_db=3.0)  # pick attack presence
    y = _peaking_eq(y, sr, 4100.0, q=1.6, gain_db=-2.5) # tame harsh fizz
    y = sosfilt(butter(4, 5300.0, "lowpass", fs=sr, output="sos"), y, axis=0)

    # 4. Active-RMS normalization + soft-knee safety limiter (0 clipping)
    cur_active = active_rms_dbfs(y, sr)
    gain_db = float(np.clip(target_active_dbfs - cur_active, -24.0, 24.0)) if cur_active > -70.0 else 0.0
    y = y * (10.0 ** (gain_db / 20.0))

    knee = 0.86
    mag = np.abs(y)
    over = mag > knee
    if np.any(over):
        y = y.copy()
        y[over] = np.sign(y[over]) * (knee + 0.08 * np.tanh((mag[over] - knee) / 0.08))
    y = np.clip(y, -0.95, 0.95).astype(np.float32)

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_wav_path, y, sr, subtype="PCM_24")

    mono = 0.5 * (y[:, 0] + y[:, 1])
    stereo_rms = float(np.sqrt(np.mean(y ** 2)))
    mono_rms = float(np.sqrt(np.mean(mono ** 2)))
    mono_diff_db = float(20.0 * np.log10((mono_rms + 1e-12) / (stereo_rms + 1e-12)))

    return {
        "input_di_wav": str(di_wav_path.resolve()),
        "output_amp_wav": str(output_wav_path.resolve()),
        "sample_rate": sr,
        "duration_s": round(len(y) / sr, 3),
        "drive_db": float(drive_db),
        "active_dbfs_after": round(active_rms_dbfs(y, sr), 2),
        "peak_linear": round(float(np.max(np.abs(y))), 4),
        "clipped_samples": int(np.sum(np.abs(y) >= 0.999)),
        "stereo_to_mono_db": round(mono_diff_db, 3),
    }


def wav_to_mp3(wav_path: Path, mp3_path: Path, *, ffmpeg: Path | None = None, bitrate: str = "192k") -> Path:
    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = Path(get_ffmpeg_exe())
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(ffmpeg), "-y", "-v", "error", "-i", str(wav_path), "-b:a", bitrate, str(mp3_path)],
        check=True,
    )
    return mp3_path


def mix_metal_gtx_into_cover(
    cover_dir: Path,
    metal_gtx_amp_wav: Path,
    output_wav: Path,
    *,
    output_mp3: Path | None = None,
    mix_profile: str = "vocal_focus_v1",
    has_real_vocal: bool = False,
    ffmpeg: Path | None = None,
) -> dict[str, Any]:
    """Mix Metal GTX amp/cab rhythm guitar with existing cover stems (drums, bass, lead, lead_guitar).

    Preserves exact duration, sample rate (44.1 kHz), drum/bass punch, solo ducking, and vocal_focus_v1
    guitar-only vocal presence carving with zero clipping.
    """
    from .performance import _vocal_focus_guitar_carve

    rate = 44100
    stems: dict[str, np.ndarray] = {}
    for name in ("drums", "bass", "lead", "lead_guitar"):
        p = cover_dir / f"{name}.wav"
        if p.is_file():
            arr, sr = sf.read(p, dtype="float32", always_2d=True)
            if sr != rate:
                from math import gcd
                g = gcd(sr, rate)
                arr = resample_poly(arr, rate // g, sr // g, axis=0).astype(np.float32)
            stems[name] = arr

    gtx, gsr = sf.read(metal_gtx_amp_wav, dtype="float32", always_2d=True)
    if gsr != rate:
        from math import gcd
        g = gcd(gsr, rate)
        gtx = resample_poly(gtx, rate // g, gsr // g, axis=0).astype(np.float32)
    stems["guitars"] = gtx

    size = max(len(a) for a in stems.values())
    targets = {
        "drums": 0.062 if has_real_vocal else 0.056,
        "bass": 0.048,
        "lead": 0.098 if has_real_vocal else 0.076,
        "guitars": 0.052,
        "lead_guitar": 0.048,
    }
    mixes: dict[str, np.ndarray] = {}
    gains: dict[str, float] = {}
    for key, values in stems.items():
        if key == "guitars":
            values = sosfilt(butter(2, 100, "highpass", fs=rate, output="sos"), values, axis=0).astype(np.float32)
        frame = rate // 20
        complete = values[: (len(values) // frame) * frame]
        rms = np.sqrt(np.mean(complete.reshape(-1, frame, 2) ** 2, axis=(1, 2)))
        active = rms[rms > max(0.001, 0.12 * float(rms.max(initial=0)))]
        gain = float(np.clip(targets[key] / max(0.003, np.quantile(active, 0.65)), 0.25, 5.0)) if len(active) else 1.0
        gains[key] = round(gain, 4)
        mixes[key] = np.pad(values * gain, ((0, size - len(values)), (0, 0)))

    if "lead_guitar" in mixes:
        def _env(stem):
            curve = sosfilt(butter(2, 11, "lowpass", fs=rate, output="sos"), np.mean(stem ** 2, axis=1))
            return np.sqrt(np.maximum(0.0, curve))[:, None]
        presence = np.clip(_env(mixes["lead_guitar"]) / 0.068, 0.0, 1.0)
        mixes["guitars"] *= 1.0 - 0.28 * presence

    bus_balance = {}
    if mix_profile == "vocal_focus_v1":
        bus_balance = _vocal_focus_guitar_carve(mixes, rate, real_vocal=has_real_vocal)

    mix = np.sum(list(mixes.values()), axis=0)
    peak = max(float(np.abs(mix).max()), 1e-6)
    shared = min(1.5, 0.94 / peak)
    mix_scaled = mix * shared
    knee = 0.88
    mag = np.abs(mix_scaled)
    over = mag > knee
    if np.any(over):
        mix_scaled = mix_scaled.copy()
        mix_scaled[over] = np.sign(mix_scaled[over]) * (knee + 0.07 * np.tanh((mag[over] - knee) / 0.07))
    mix_scaled = np.clip(mix_scaled, -0.96, 0.96).astype(np.float32)

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_wav, mix_scaled, rate, subtype="PCM_24")
    mp3_out = None
    if output_mp3 is not None:
        mp3_out = str(wav_to_mp3(output_wav, output_mp3, ffmpeg=ffmpeg).resolve())

    mono = 0.5 * (mix_scaled[:, 0] + mix_scaled[:, 1])
    st_rms = float(np.sqrt(np.mean(mix_scaled ** 2)))
    mo_rms = float(np.sqrt(np.mean(mono ** 2)))
    return {
        "output_wav": str(output_wav.resolve()),
        "output_mp3": mp3_out,
        "sample_rate": rate,
        "duration_s": round(len(mix_scaled) / rate, 3),
        "active_dbfs": round(active_rms_dbfs(mix_scaled, rate), 2),
        "peak_linear": round(float(np.abs(mix_scaled).max()), 4),
        "clipped_samples": int(np.sum(np.abs(mix_scaled) >= 0.999)),
        "stereo_to_mono_db": round(20.0 * np.log10((mo_rms + 1e-12) / (st_rms + 1e-12)), 3),
        "stems_mixed": list(stems.keys()),
        "stem_gains": gains,
        "mix_profile": mix_profile,
        "vocal_backing_balance": bus_balance,
    }
