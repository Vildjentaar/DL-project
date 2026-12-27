"""Render a MIDI lead line with recorded electric-guitar attacks and amp shaping."""

from io import BytesIO
from zipfile import ZipFile

from mido import MidiFile
import numpy as np
from scipy.signal import butter, sosfilt


def build_lead_bank(archive, output):
    """Align long Guitar-TECHS DI takes to their labeled string and pitch."""
    import soundfile as sf

    prefix = "P1_techniques"
    with ZipFile(archive) as data:
        midi = MidiFile(file=BytesIO(data.read(f"{prefix}/midi/midi_Vibrato.mid")))
        di, rate = sf.read(BytesIO(data.read(f"{prefix}/audio/directinput/directinput_Vibrato.wav")),
                           dtype="float32", always_2d=True)
    hop = int(rate*0.004)
    samples, pitches = [], []
    highpass = butter(2, 72, "highpass", fs=rate, output="sos")
    for track in midi.tracks[1:]:
        now = 0
        for event in track:
            now += event.time
            if event.type != "note_on" or not event.velocity or not 51 <= event.note <= 82:
                continue
            beat = now / midi.ticks_per_beat
            # This technique recording uses one tempo throughout.
            tempo = next(msg.tempo for msg in midi.tracks[0] if msg.type == "set_tempo")
            nominal = round(beat*tempo*rate/1e6)
            left = max(0, nominal-round(0.20*rate))
            window = di[left:left+96*hop].reshape(-1, hop, 2)
            rms = np.sqrt(np.mean(window**2, axis=1))
            channel = int(rms.max(axis=0).argmax())
            onset = np.flatnonzero(rms[:,channel] >= max(0.001, rms[:,channel].max()*0.20))
            if not len(onset):
                continue
            start = left+max(0, int(onset[0])-1)*hop
            length = int(rate*2.65)
            chunk = sosfilt(highpass, di[start:start+length,channel]).astype(np.float32)
            if len(chunk) != length:
                continue
            level = np.quantile(np.abs(chunk[:rate//6]), 0.90)
            if level < 0.001:
                continue
            chunk *= 0.38/level
            release = rate//12
            chunk[-release:] *= np.linspace(1, 0, release, dtype=np.float32)
            samples.append(chunk)
            pitches.append(event.note)
    if len(set(pitches)) < 20:
        raise ValueError("Not enough distinct lead guitar pitches for the sample bank")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, samples=np.stack(samples), pitches=pitches, rate=rate)
    return {"takes": len(samples), "distinct_pitches": len(set(pitches)), "range": [min(pitches), max(pitches)]}


def render_recorded_lead(midi, bank, rate, seconds):
    """Follow lead pitch bends while using recorded string attacks and decay."""
    with np.load(bank, allow_pickle=False) as data:
        pitches, samples = data["pitches"], data["samples"]
        if int(data["rate"]) != rate:
            raise ValueError("Lead sample bank rate does not match the mix")
    length = round(seconds[-1]*rate)+rate//2
    dry = np.zeros(length, dtype=np.float32)
    track = next(t for t in midi.tracks if t.name == "guitar_feature")
    now = 0
    active, notes, bends = {}, [], {}
    for event in track:
        now += event.time
        if event.type == "pitchwheel":
            bends[now] = event.pitch * (2/8192)
        elif event.type == "note_on" and event.velocity:
            active[event.note] = (now, event.velocity)
        elif event.type in {"note_off", "note_on"} and event.note in active:
            start, velocity = active.pop(event.note)
            notes.append((start, now, event.note, velocity))
    bend_ticks = np.array(list(bends), dtype=int)
    bend_values = np.array(list(bends.values()))
    for i, (start, end, pitch, velocity) in enumerate(notes):
        first, stop = np.rint(seconds[[start,end]]*rate).astype(int)
        frames = stop-first
        if frames < 2:
            continue
        distance = abs(pitches-pitch)
        takes = np.flatnonzero(distance == distance.min())
        take = takes[i%len(takes)]
        times = first+np.arange(frames)
        mask = (bend_ticks >= start) & (bend_ticks < end)
        if mask.any():
            control = np.interp(times, seconds[bend_ticks[mask]]*rate, bend_values[mask])
        else:
            control = 0.0
        speed = np.broadcast_to(2**((pitch-pitches[take]+control)/12), frames)
        offset = np.r_[0, np.cumsum(speed[:-1])]
        waveform = np.interp(offset, np.arange(samples.shape[1]), samples[take], right=0)
        release = min(rate//28, frames//2)
        waveform[-release:] *= np.linspace(1,0,release)
        dry[first:stop] += waveform.astype(np.float32)*(velocity/100)**1.4
    # Two asymmetric saturation stages and a band-limited cabinet response.
    driven = np.tanh(2.4*dry + 0.20*dry**2)
    driven = np.tanh(1.55*driven)
    cab = butter(2, (145, 4150), "bandpass", fs=rate, output="sos")
    center = sosfilt(cab, driven).astype(np.float32)
    stereo = np.column_stack((center*0.96,center*0.92))
    slap = sosfilt(butter(2, 2100, "lowpass", fs=rate, output="sos"), center)
    for side, delay, level in ((0, 0.091, 0.122), (1, 0.137, 0.146), (0, 0.228, 0.066)):
        frames = round(delay*rate)
        stereo[frames:,side] += level*slap[:-frames]
    return stereo
