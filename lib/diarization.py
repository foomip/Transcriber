"""
diarization — zero-dependency speaker channel attribution.

Responsibilities:
    - Read a stereo WAV recorded by record_meeting.sh (left = desktop
      loopback, right = microphone) and decide, per transcript segment,
      which channel dominated.
    - Expose the fixed channel labels used in transcripts and reports.

This is channel attribution, not acoustic speaker diarization: it can only
separate the local microphone from everything arriving through the desktop
loopback. Telling two remote participants apart needs a real diarization
model and is deliberately out of scope here.

No third-party dependency beyond numpy, which already ships with
ctranslate2, is required.
"""

import json
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Channel layout written by record_meeting.sh in stereo mode.
CHANNEL_LAYOUT_VERSION = 1
CHANNEL_MARKER_SUFFIX = ".channels.json"
DESKTOP_CHANNEL_LABEL = "REMOTE"
MIC_CHANNEL_LABEL = "ME"
CHANNEL_LABELS = (DESKTOP_CHANNEL_LABEL, MIC_CHANNEL_LABEL)

# Frame analysis constants. Frames are short enough that a handover inside a
# Whisper segment shows up as two groups of frames instead of one blur.
FRAME_SECONDS = 0.1
NOISE_FLOOR_PERCENTILE = 20
DOMINANCE_MARGIN_DB = 6.0
MAJORITY_RATIO = 0.7

_INT16_MAX = 32768.0
_EPSILON = 1e-10


class DiarizationError(Exception):
    """Raised when channel attribution cannot be performed."""


@dataclass(frozen=True)
class ChannelAttribution:
    """Per-segment channel decision for one recording."""

    labels: tuple[str, ...]
    segment_labels: list[str | None]

    @property
    def available(self) -> bool:
        return bool(self.labels)


def channel_marker_path(audio_path: str) -> Path:
    """Return the provenance marker path for *audio_path*."""
    return Path(audio_path).with_suffix(Path(audio_path).suffix + CHANNEL_MARKER_SUFFIX)


def channel_marker_payload() -> dict[str, object]:
    """Return the marker contents describing the stereo channel layout."""
    return {
        "version": CHANNEL_LAYOUT_VERSION,
        "left": DESKTOP_CHANNEL_LABEL,
        "right": MIC_CHANNEL_LABEL,
    }


def write_channel_marker(audio_path: str) -> Path:
    """Write the provenance marker for *audio_path* and return its path."""
    marker = channel_marker_path(audio_path)
    marker.write_text(
        json.dumps(channel_marker_payload(), indent=2) + "\n", encoding="utf-8"
    )
    return marker


def has_channel_marker(audio_path: str) -> bool:
    """Return True when *audio_path* was recorded with the stereo layout."""
    return channel_marker_path(audio_path).is_file()


def read_channel_audio(audio_path: str) -> tuple[np.ndarray, int]:
    """Read *audio_path* as a float32 ``(frames, channels)`` array.

    Raises ``DiarizationError`` for unreadable files and for anything that is
    not 16-bit PCM stereo, so callers can fall back to unlabelled output.
    """
    try:
        with wave.open(audio_path, "rb") as handle:
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            sample_rate = handle.getframerate()
            raw = handle.readframes(handle.getnframes())
    except (wave.Error, EOFError, OSError) as exc:
        raise DiarizationError(f"cannot read {audio_path}: {exc}") from exc

    if channels != 2 or sample_width != 2:
        raise DiarizationError(
            f"{audio_path} is {channels} channel(s) at {sample_width * 8}-bit; "
            "channel attribution needs 16-bit stereo"
        )

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / _INT16_MAX
    return samples.reshape(-1, 2), sample_rate


def channel_noise_floors(frames: np.ndarray) -> np.ndarray:
    """Return a per-channel noise floor as an absolute linear level."""
    if frames.size == 0:
        return np.zeros(frames.shape[1], dtype=np.float32)
    magnitudes = np.abs(frames)
    floors = np.percentile(magnitudes, NOISE_FLOOR_PERCENTILE, axis=0)
    peak = float(magnitudes.max()) if magnitudes.size else 0.0
    # A channel that is effectively silent still needs a usable reference,
    # otherwise its own dither would look like a dominant signal.
    relative_floor = max(peak * 1e-3, _EPSILON)
    return np.maximum(floors.astype(np.float32), relative_floor)


def dominant_channel(frames: np.ndarray, floors: np.ndarray) -> str | None:
    """Return the dominant channel label for *frames*, or None when unclear.

    *frames* is a ``(samples, 2)`` block and *floors* the recording-wide
    per-channel noise floor from :func:`channel_noise_floors`. A frame counts
    for a channel when that channel clears its own floor and beats the other
    channel by ``DOMINANCE_MARGIN_DB``; a segment is labelled only when one
    channel holds ``MAJORITY_RATIO`` of the decided frames.
    """
    if frames.size == 0:
        return None

    levels = np.sqrt(np.mean(np.square(frames), axis=0))
    # Silence must stay silent: log10(0) would produce inf/NaN margins.
    decibels = 20.0 * np.log10(np.maximum(levels, _EPSILON) / floors)
    margin = decibels[0] - decibels[1]

    if margin >= DOMINANCE_MARGIN_DB:
        return DESKTOP_CHANNEL_LABEL
    if margin <= -DOMINANCE_MARGIN_DB:
        return MIC_CHANNEL_LABEL
    return None


def attribute_segments(
    audio_path: str,
    segments: list[tuple[float, float]],
) -> ChannelAttribution:
    """Return a channel label per segment for a stereo recording.

    Segments that are silent, overlapping, or where both channels are within
    ``DOMINANCE_MARGIN_DB`` are left unlabelled (None).
    """
    frames, sample_rate = read_channel_audio(audio_path)
    total = frames.shape[0]
    frame_length = max(1, int(round(FRAME_SECONDS * sample_rate)))
    # One recording-wide floor: a per-segment floor would normalise a quiet
    # segment's own noise up to the level of the speech inside it.
    floors = channel_noise_floors(frames)
    labels: list[str | None] = []

    for start, end in segments:
        first = min(total, max(0, int(start * sample_rate)))
        last = min(total, max(first, int(end * sample_rate)))
        block = frames[first:last]
        if block.shape[0] < frame_length:
            labels.append(None)
            continue

        usable = block.shape[0] - block.shape[0] % frame_length
        windowed = block[:usable].reshape(-1, frame_length, 2)
        votes = [dominant_channel(frame, floors) for frame in windowed]
        decided = [vote for vote in votes if vote is not None]
        if not decided:
            labels.append(None)
            continue

        winner = max(set(decided), key=decided.count)
        if decided.count(winner) / len(decided) >= MAJORITY_RATIO:
            labels.append(winner)
        else:
            labels.append(None)

    return ChannelAttribution(labels=tuple(CHANNEL_LABELS), segment_labels=labels)