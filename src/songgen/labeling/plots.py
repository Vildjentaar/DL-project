"""Plot helpers for count curves and labeled intervals (S2/S3/S4)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABEL_COLORS = {
    "intro": "#9ecae1", "verse": "#c7e9c0", "chorus": "#fdae6b",
    "bridge": "#d4b9da", "outro": "#d9d9d9",
}


def plot_song(counts, result, title: str, path) -> None:
    """Raw count curve, quantized levels before/after cleaning, labeled intervals."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    a.step(range(len(counts)), counts, where="post", color="k")
    a.set_ylabel("active tracks")
    a.set_title(title)
    b.step(range(len(result.raw_levels)), result.raw_levels, where="post",
           color="gray", alpha=0.6, label="raw levels")
    b.step(range(len(result.cleaned_levels)), result.cleaned_levels, where="post",
           color="C3", label="cleaned levels")
    for iv in result.intervals:
        for ax in (a, b):
            ax.axvspan(iv.start, iv.end, color=LABEL_COLORS[iv.label], alpha=0.35)
        b.text((iv.start + iv.end) / 2, 0.1, iv.label, ha="center", fontsize=8)
    b.set_xlabel("bar")
    b.set_ylabel("level")
    b.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
