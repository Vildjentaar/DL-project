"""Assembly, humanization, drum mapping, and MIDI/audio rendering."""

from .synth import (
    render_events_to_wav,
    render_multitrack_to_wav,
    synth_role_audio,
)

__all__ = [
    "create_multitrack_midi",
    "events_to_midi",
    "export_chunk_from_store",
    "export_multitrack_tokens",
    "export_role_tokens_to_midi",
    "render_events_to_wav",
    "render_multitrack_to_wav",
    "synth_role_audio",
]


def __getattr__(name: str):
    if name in (
        "create_multitrack_midi",
        "events_to_midi",
        "export_chunk_from_store",
        "export_multitrack_tokens",
        "export_role_tokens_to_midi",
    ):
        from . import export_midi
        return getattr(export_midi, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
