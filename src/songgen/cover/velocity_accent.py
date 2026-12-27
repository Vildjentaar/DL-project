"""Role-based velocity / accent predictor (Stage 3 of arrangement_quality_v2).

Preserves Mode E's exact note onset steps, pitches, durations, and riff core; predicts ONLY
per-attack accent probability & bounded velocity shaping per role (drums, rhythm guitar, bass)
conditioned on metric position, source accent evidence, section energy, and riff-repeat context.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .character import track_pitch_events
from .source_aware import BAR, KICK, SNARE

VEL_FEATURES = 18
VEL_FEATURES_V3 = 22  # Zero-reference-velocity-leakage features + lead-interaction headroom
VEL_FEATURES_V4 = 32  # Zero-leak + cross-role co-onsets (kick/snare/rhythm), IOI, duration, pitch jump, chord change
SUPPORTED_ROLES = ("drums", "rhythm", "bass")


class RoleVelocityNet(nn.Module):
    """Compact BiGRU + linear head predicting per-attack accent logit and bounded velocity delta."""

    def __init__(self, in_dim: int = VEL_FEATURES, hidden: int = 48, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden) if dropout > 0 else nn.Identity(),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Linear(hidden, 2)  # [accent_logit, raw_delta_vel]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.proj(x)
        h, _ = self.gru(p)
        out = self.head(h + p if isinstance(self.proj[1], nn.LayerNorm) else h)
        accent_logit = out[..., 0]
        delta_vel = 16.0 * torch.tanh(out[..., 1])
        return accent_logit, delta_vel


def extract_source_role_velocity_map(source_midi, window_parts: dict, lead_key, start_bar: int, bars: int) -> dict:
    """Extract per-role step -> (z_score, is_accent, has_var_vel) from the source MIDI window."""
    tpb = source_midi.ticks_per_beat
    offset = (start_bar - 1) * 4 * tpb
    end_tick = offset + bars * 4 * tpb

    raw_by_role: dict[str, list[tuple[int, int]]] = {"drums": [], "rhythm": [], "bass": []}
    for key in window_parts:
        if key == lead_key:
            continue
        _, ch, prog, _ = key
        if ch == 9:
            role = "drums"
        elif 32 <= prog <= 39:
            role = "bass"
        else:
            role = "rhythm"
        for s_on, _, _, vel in track_pitch_events(source_midi, key):
            if offset <= s_on < end_tick:
                step = round(4.0 * (s_on - offset) / tpb)
                if 0 <= step < bars * BAR:
                    raw_by_role[role].append((step, int(vel)))

    out = {}
    for role, pairs in raw_by_role.items():
        if not pairs:
            out[role] = {"has_var_vel": False, "by_step": {}}
            continue
        vals = np.array([v for _, v in pairs], dtype=np.float32)
        std = float(np.std(vals))
        med = float(np.median(vals))
        has_var = (std >= 4.0) and (len(set(vals.tolist())) >= 4) and bool(np.any(vals > med))
        by_step: dict[int, tuple[float, float]] = {}
        step_vels: dict[int, list[int]] = defaultdict(list)
        for st, v in pairs:
            step_vels[st].append(v)
        for st, vs in step_vels.items():
            vmax = float(max(vs))
            z = float(np.clip((vmax - med) / max(std, 1.0), -2.5, 2.5)) if has_var else 0.0
            acc = 1.0 if (has_var and vmax > med) else 0.0
            by_step[st] = (z, acc)
        out[role] = {"has_var_vel": has_var, "by_step": by_step}
    return out


def build_role_attack_features(
    steps: list[int],
    kinds: list[str],
    src_role_info: dict,
    levels: np.ndarray,
    tiers: list[str],
) -> np.ndarray:
    """Build [N, 18] runtime-available feature matrix for a sorted list of attack steps in one role."""
    n = len(steps)
    feats = np.zeros((n, VEL_FEATURES), dtype=np.float32)
    has_var = 1.0 if src_role_info.get("has_var_vel", False) else 0.0
    by_step = src_role_info.get("by_step", {})
    step_set_open = {st for st, k in zip(steps, kinds) if k in ("open", "sustain")}

    for i, (st, kd) in enumerate(zip(steps, kinds)):
        pos = st % BAR
        b = min(len(levels) - 1, max(0, st // BAR))
        ang_bar = 2.0 * np.pi * pos / 16.0
        ang_hb = 2.0 * np.pi * (pos % 8) / 8.0
        feats[i, 0] = np.sin(ang_bar)
        feats[i, 1] = np.cos(ang_bar)
        feats[i, 2] = np.sin(ang_hb)
        feats[i, 3] = np.cos(ang_hb)
        feats[i, 4] = 1.0 if pos == 0 else 0.0
        feats[i, 5] = 1.0 if pos in (4, 12) else 0.0
        feats[i, 6] = 1.0 if pos == 8 else 0.0
        feats[i, 7] = 1.0 if (pos % 2 == 1) else 0.0
        feats[i, 8] = has_var
        if st in by_step:
            z, acc = by_step[st]
            feats[i, 9] = z
            feats[i, 10] = acc
            feats[i, 11] = 1.0
        feats[i, 12] = float(np.clip(levels[b], 0.0, 1.0))
        t = tiers[b] if b < len(tiers) else "mid"
        feats[i, 13] = 1.0 if t == "low" else 0.0
        feats[i, 14] = 1.0 if t in ("mid", "solo") else 0.0
        feats[i, 15] = 1.0 if t == "high" else 0.0
        feats[i, 16] = 1.0 if (st - 32) in step_set_open else 0.0
        feats[i, 17] = 1.0 if kd in ("open", "sustain") else 0.0
    return feats


def build_role_attack_features_v3(
    steps: list[int],
    kinds: list[str],
    src_onset_steps: set[int],
    levels: np.ndarray,
    tiers: list[str],
    lead_notes: list[tuple[int, int, int]],
    lead_bar_vels: np.ndarray,
    bars: int,
) -> np.ndarray:
    """Build [N, 22] strictly ZERO-REFERENCE-VELOCITY-LEAKAGE features for one role.

    NEVER reads target-role reference velocities (`src_vel_z` / `src_is_accent` are completely absent).
    Uses ONLY metric structure, source rhythmic onset presence/density, section energy, riff context,
    and runtime-available lead activity/headroom so rhythm guitar learns to yield space under busy/quiet lead.
    """
    n = len(steps)
    feats = np.zeros((n, VEL_FEATURES_V3), dtype=np.float32)
    step_set_open = {st for st, k in zip(steps, kinds) if k in ("open", "sustain")}

    src_bar_counts = np.zeros(max(1, bars), dtype=np.float32)
    for st in src_onset_steps:
        b = st // BAR
        if 0 <= b < bars:
            src_bar_counts[b] += 1.0

    lead_bar_counts = np.zeros(max(1, bars), dtype=np.float32)
    lead_onset_steps: set[int] = set()
    for pos, _pitch, dur in lead_notes:
        if dur <= 0:
            continue
        p = int(pos)
        b = p // BAR
        if 0 <= b < bars:
            lead_bar_counts[b] += 1.0
            lead_onset_steps.add(p)

    for i, (st, kd) in enumerate(zip(steps, kinds)):
        pos = st % BAR
        b = min(max(0, bars - 1), max(0, st // BAR))
        ang_bar = 2.0 * np.pi * pos / 16.0
        ang_hb = 2.0 * np.pi * (pos % 8) / 8.0
        # [0:8] metric hierarchy
        feats[i, 0] = np.sin(ang_bar)
        feats[i, 1] = np.cos(ang_bar)
        feats[i, 2] = np.sin(ang_hb)
        feats[i, 3] = np.cos(ang_hb)
        feats[i, 4] = 1.0 if pos == 0 else 0.0
        feats[i, 5] = 1.0 if pos in (4, 12) else 0.0
        feats[i, 6] = 1.0 if pos == 8 else 0.0
        feats[i, 7] = 1.0 if (pos % 2 == 1) else 0.0
        # [8:11] source rhythmic onset presence ONLY (ZERO velocity!)
        feats[i, 8] = 1.0 if st in src_onset_steps else 0.0
        feats[i, 9] = 1.0 if (st - 1) in src_onset_steps or (st + 1) in src_onset_steps else 0.0
        feats[i, 10] = float(min(1.0, src_bar_counts[b] / 12.0))
        # [11:15] section energy
        feats[i, 11] = float(np.clip(levels[b], 0.0, 1.0)) if b < len(levels) else 0.5
        t = tiers[b] if b < len(tiers) else "mid"
        feats[i, 12] = 1.0 if t == "low" else 0.0
        feats[i, 13] = 1.0 if t in ("mid", "solo") else 0.0
        feats[i, 14] = 1.0 if t == "high" else 0.0
        # [15:18] riff & phrase structure
        feats[i, 15] = 1.0 if (st - 32) in step_set_open else 0.0
        feats[i, 16] = 1.0 if kd in ("open", "sustain") else 0.0
        feats[i, 17] = 1.0 if ((b + 1) % 4 == 0) else 0.0
        # [18:22] lead interaction context (runtime-available)
        lb_c = float(lead_bar_counts[b])
        feats[i, 18] = 1.0 if lb_c > 0 else 0.0
        feats[i, 19] = float(min(1.0, lb_c / 10.0))
        feats[i, 20] = 1.0 if any((st + d) in lead_onset_steps for d in (-1, 0, 1)) else 0.0
        lv = float(lead_bar_vels[b]) if b < len(lead_bar_vels) and lead_bar_vels[b] > 0 else 96.0
        feats[i, 21] = float(np.clip((lv - 90.0) / 30.0, -1.0, 1.0))
    return feats


def extract_lead_bar_velocities(source_midi, lead_key, start_bar: int, bars: int) -> np.ndarray:
    """Compute mean lead note velocity per bar (runtime-available; strictly lead track only)."""
    bar_vels: list[list[int]] = [[] for _ in range(max(1, bars))]
    if source_midi is None or lead_key is None:
        return np.full(max(1, bars), 96.0, dtype=np.float32)
    tpb = source_midi.ticks_per_beat
    offset = (start_bar - 1) * 4 * tpb
    end_tick = offset + bars * 4 * tpb
    for s_on, _, _, vel in track_pitch_events(source_midi, lead_key):
        if offset <= s_on < end_tick:
            b = int(round(4.0 * (s_on - offset) / tpb)) // BAR
            if 0 <= b < bars:
                bar_vels[b].append(int(vel))
    all_v = [v for vs in bar_vels for v in vs]
    fallback = float(np.mean(all_v)) if all_v else 96.0
    return np.array([float(np.mean(vs)) if vs else fallback for vs in bar_vels], dtype=np.float32)


def apply_busy_lead_velocity_cap(
    notes: list,
    lead_notes: list[tuple[int, int, int]],
    lead_bar_vels: np.ndarray,
    bars: int,
    *,
    busy_threshold_onsets: int = 4,
    lead_margin: float = 5.0,
    min_cap: int = 66,
    max_cap: int = 92,
) -> tuple[list, dict]:
    """Simple deterministic velocity-ceiling rule baseline for rhythm guitar under busy lead.

    Preserves 100% of note steps, pitches, durations, non-rhythm tracks, and within-bar strong-beat
    relative accent contrast (downbeats remain strictly louder than offbeats) while preventing rhythm
    guitar from overpowering busy/quiet lead passages.
    """
    lead_counts = np.zeros(max(1, bars), dtype=int)
    for pos, _p, dur in lead_notes:
        if dur > 0:
            b = int(pos) // BAR
            if 0 <= b < bars:
                lead_counts[b] += 1

    updated = list(notes)
    capped_bars: set[int] = set()
    capped_notes = 0
    for b in range(bars):
        if lead_counts[b] < busy_threshold_onsets:
            continue
        lv = float(lead_bar_vels[b]) if b < len(lead_bar_vels) else 96.0
        cap = int(np.clip(round(lv - lead_margin), min_cap, max_cap))
        rhy_idxs = [i for i, n in enumerate(updated) if n.role == "rhythm" and (n.step // BAR) == b]
        if not rhy_idxs:
            continue
        bar_max = max(updated[i].vel for i in rhy_idxs)
        if bar_max <= cap:
            continue
        # Shift the bar's rhythm velocities down linearly so strong-beat relative contour stays intact!
        shift = bar_max - cap
        capped_bars.add(b + 1)
        for i in rhy_idxs:
            new_v = int(np.clip(updated[i].vel - shift, 44, cap))
            if new_v != updated[i].vel:
                capped_notes += 1
            updated[i] = replace(updated[i], vel=new_v)
    return updated, {
        "busy_lead_capped_bars_count": len(capped_bars),
        "busy_lead_capped_notes": capped_notes,
        "busy_threshold_onsets": busy_threshold_onsets,
        "lead_margin": lead_margin,
    }


def build_role_attack_features_v4(
    steps: list[int],
    kinds: list[str],
    pitches: list[int],
    durs: list[int],
    src_onset_steps: set[int],
    levels: np.ndarray,
    tiers: list[str],
    lead_notes: list[tuple[int, int, int]],
    lead_bar_vels: np.ndarray,
    bars: int,
    *,
    kick_steps: set[int] = frozenset(),
    snare_steps: set[int] = frozenset(),
    rhythm_open_steps: set[int] = frozenset(),
    chord_change_slots: set[int] = frozenset(),
) -> np.ndarray:
    """Build [N, 32] strictly ZERO-REFERENCE-VELOCITY-LEAKAGE cross-role structural features.

    Extends v3 (22d) with 10 runtime-available musical accent cues:
      [22] ioi_prev_norm, [23] ioi_next_norm, [24] note_dur_norm,
      [25] pitch_jump_norm, [26] pitch_rel_role_mean,
      [27] is_chord_change, [28] kick_co_onset, [29] snare_co_onset,
      [30] rhythm_open_co_onset, [31] is_section_entry_bar.
    NEVER reads any target-role reference velocity!
    """
    base = build_role_attack_features_v3(
        steps, kinds, src_onset_steps, levels, tiers, lead_notes, lead_bar_vels, bars
    )
    n = len(steps)
    extra = np.zeros((n, VEL_FEATURES_V4 - VEL_FEATURES_V3), dtype=np.float32)
    mean_p = float(np.mean(pitches)) if pitches else 48.0
    for i, (st, pt, dr) in enumerate(zip(steps, pitches, durs)):
        ioi_prev = float(st - steps[i - 1]) if i > 0 else 8.0
        ioi_next = float(steps[i + 1] - st) if i + 1 < n else 8.0
        p_jump = float(abs(pt - pitches[i - 1])) if i > 0 else 0.0
        b = min(max(0, bars - 1), max(0, st // BAR))
        is_sec_entry = (b == 0) or (b < len(tiers) and b - 1 >= 0 and tiers[b] != tiers[b - 1])
        extra[i, 0] = min(1.0, ioi_prev / 8.0)
        extra[i, 1] = min(1.0, ioi_next / 8.0)
        extra[i, 2] = min(1.0, float(max(1, dr)) / 8.0)
        extra[i, 3] = min(1.0, p_jump / 12.0)
        extra[i, 4] = float(np.clip((float(pt) - mean_p) / 12.0, -1.0, 1.0))
        extra[i, 5] = 1.0 if (st // 8) in chord_change_slots else 0.0
        extra[i, 6] = 1.0 if st in kick_steps else 0.0
        extra[i, 7] = 1.0 if st in snare_steps else 0.0
        extra[i, 8] = 1.0 if st in rhythm_open_steps else 0.0
        extra[i, 9] = 1.0 if is_sec_entry else 0.0
    return np.concatenate([base, extra], axis=-1)


def load_velocity_models(checkpoint: Path) -> tuple[dict[str, RoleVelocityNet], dict]:
    blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
    default_in = int(blob.get("in_dim", VEL_FEATURES))
    default_hid = int(blob.get("hidden", 48))
    role_cfgs = blob.get("role_configs", {})
    models = {}
    for role, state in blob["models"].items():
        rc = role_cfgs.get(role, {})
        in_dim = int(rc.get("in_dim", default_in))
        hid = int(rc.get("hidden", default_hid))
        use_ln = any(k.startswith("proj.1.weight") for k in state.keys())
        net = RoleVelocityNet(in_dim=in_dim, hidden=hid, dropout=(0.15 if use_ln else 0.0))
        net.load_state_dict(state)
        models[role] = net.eval()
    meta = dict(blob.get("meta", {}))
    meta["in_dim"] = default_in
    meta["role_configs"] = role_cfgs
    meta["feature_version"] = blob.get(
        "feature_version",
        "v4_modular_zero_leak" if role_cfgs else ("v3_zero_leak" if default_in == VEL_FEATURES_V3 else "v2_legacy"),
    )
    return models, meta


@torch.inference_mode()
def apply_role_velocity_models(
    notes: list,
    models: dict[str, RoleVelocityNet],
    source_midi,
    window_parts: dict,
    lead_key,
    levels: np.ndarray,
    tiers: list[str],
    start_bar: int,
    bars: int,
    *,
    accent_thresholds: dict[str, float] | None = None,
    lead_notes: list[tuple[int, int, int]] | None = None,
    zero_source_velocity: bool = False,
    busy_lead_cap: bool = False,
    role_configs: dict[str, dict] | None = None,
) -> tuple[list, dict]:
    """Adjust ONLY note velocities of enabled roles while keeping steps, pitches, durations 100% fixed."""
    src_map = extract_source_role_velocity_map(source_midi, window_parts, lead_key, start_bar, bars)
    lead_bar_vels = extract_lead_bar_velocities(source_midi, lead_key, start_bar, bars)
    if lead_notes is None:
        lead_notes = [(n.step, n.pitch, n.dur) for n in notes if n.role == "lead"]
    thresholds = accent_thresholds or {r: 0.50 for r in SUPPORTED_ROLES}
    updated = list(notes)
    stats = {}

    # Precompute cross-role runtime onset sets for v4 zero-leak models
    kick_steps = {n.step for n in updated if n.role == "drums" and n.pitch in (KICK, 35, 36)}
    snare_steps = {n.step for n in updated if n.role == "drums" and n.pitch in (SNARE, 38, 40)}
    rhythm_open_steps = {n.step for n in updated if n.role == "rhythm" and getattr(n, "kind", "open") in ("open", "sustain")}
    # Detect chord-root changes from bass notes (runtime-available arranged harmony!)
    bass_slot_p: dict[int, int] = {}
    for n in updated:
        if n.role == "bass":
            bass_slot_p.setdefault(n.step // 8, n.pitch % 12)
    chord_change_slots: set[int] = set()
    prev_bp = None
    for sl in sorted(bass_slot_p):
        if prev_bp is not None and bass_slot_p[sl] != prev_bp:
            chord_change_slots.add(sl)
        prev_bp = bass_slot_p[sl]

    for role, net in models.items():
        idxs = [i for i, n in enumerate(updated) if n.role == role]
        if not idxs:
            continue
        by_step_idx: dict[int, list[int]] = defaultdict(list)
        for i in idxs:
            by_step_idx[updated[i].step].append(i)
        steps = sorted(by_step_idx)
        kinds = [getattr(updated[by_step_idx[st][0]], "kind", "open") for st in steps]
        pitches = [min(updated[i].pitch for i in by_step_idx[st]) for st in steps]
        durs = [max(updated[i].dur for i in by_step_idx[st]) for st in steps]
        in_dim = int(net.proj[0].in_features)
        if in_dim == VEL_FEATURES_V4:
            src_onsets = set(src_map[role]["by_step"].keys())
            x = build_role_attack_features_v4(
                steps, kinds, pitches, durs, src_onsets, levels, tiers, lead_notes, lead_bar_vels, bars,
                kick_steps=kick_steps, snare_steps=snare_steps,
                rhythm_open_steps=rhythm_open_steps, chord_change_slots=chord_change_slots,
            )
            fver = "v4_crossrole_zero_leak"
        elif in_dim == VEL_FEATURES_V3:
            src_onsets = set(src_map[role]["by_step"].keys())
            x = build_role_attack_features_v3(
                steps, kinds, src_onsets, levels, tiers, lead_notes, lead_bar_vels, bars
            )
            fver = "v3_zero_leak"
        else:
            x = build_role_attack_features(steps, kinds, src_map[role], levels, tiers)
            rc_src = (role_configs or {}).get(role, {}).get("source", "")
            force_zero = zero_source_velocity or ("noleak" in str(rc_src))
            if force_zero:
                x[:, 8:11] = 0.0
            fver = "v2_legacy_noleak" if force_zero else "v2_legacy"
        logits, deltas = net(torch.from_numpy(x).unsqueeze(0))
        probs = torch.sigmoid(logits[0]).numpy()
        dvels = deltas[0].numpy()

        thr = float(thresholds.get(role, 0.50))
        role_med = float(np.median([updated[i].vel for i in idxs]))
        lo_v, hi_v = (46, 118) if role == "drums" else ((48, 112) if role == "bass" else (46, 112))
        n_acc = 0
        for st, prob, dv in zip(steps, probs, dvels):
            is_acc = bool(prob >= thr)
            if is_acc:
                n_acc += 1
            for i in by_step_idx[st]:
                orig_v = updated[i].vel
                if is_acc:
                    target_v = max(role_med + 4.0, orig_v + 0.5 * float(dv) + 6.0 * (float(prob) - thr))
                else:
                    target_v = min(role_med - 2.0, orig_v + 0.5 * float(dv) - 6.0 * (thr - float(prob)))
                new_v = int(np.clip(round(target_v), lo_v, hi_v))
                updated[i] = replace(updated[i], vel=new_v)
        stats[role] = {
            "steps": len(steps),
            "predicted_accents": n_acc,
            "source_var_vel": src_map[role]["has_var_vel"],
            "feature_version": fver,
        }
    if busy_lead_cap:
        updated, cap_stats = apply_busy_lead_velocity_cap(updated, lead_notes, lead_bar_vels, bars)
        stats["busy_lead_cap"] = cap_stats
    return updated, stats
