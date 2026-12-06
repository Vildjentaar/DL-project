"""Piano-roll visualisation of token events (TensorBoard samples, lecture visuals)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..data.drums import DRUM_CLASSES


def _draw(ax, role, events, n_bars, title):
    ax.set_xlim(0, n_bars * 16)
    for b in range(n_bars + 1):
        ax.axvline(b * 16, color="k", lw=0.8)
    for beat in range(n_bars * 4):
        ax.axvline(beat * 4, color="gray", lw=0.3)
    if role == "drums":
        for e in events:
            ax.plot([e.bar * 16 + e.pos], [e.value], "s", color="C3", ms=4)
        ax.set_yticks(range(12))
        ax.set_yticklabels(DRUM_CLASSES, fontsize=6)
        ax.set_ylim(-1, 12)
    else:
        for e in events:
            x = e.bar * 16 + e.pos
            ax.barh(e.value, e.dur, left=x, height=0.9, color="C0")
        if events:
            ax.set_ylim(min(e.value for e in events) - 2, max(e.value for e in events) + 2)
    ax.set_title(title, fontsize=8)


def render_pair(role, truth, sample, n_bars, title) -> np.ndarray:
    """Ground truth above model sample; returns an HWC uint8 image."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 5))
    _draw(axes[0], role, truth, n_bars, f"{title} - ground truth")
    if sample is None:
        axes[1].text(0.5, 0.5, "sample failed to decode", ha="center", va="center")
        axes[1].set_axis_off()
    else:
        _draw(axes[1], role, sample, n_bars, "model sample (unconstrained)")
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img
