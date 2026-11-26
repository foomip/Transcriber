"""
Tests for lib/diarization.py.

All audio is synthesised in-memory or written to tmp_path, so these tests
never touch a real recording, a GPU, or the network.
"""

import json
import wave

import numpy as np
import pytest

from lib import diarization


def write_wav(path, stereo_frames, sample_rate=16000, channels=2, width=2):
    """Write float audio in [-1, 1] as 16-bit PCM and return the path."""
    pcm = np.clip(stereo_frames, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return str(path)


def stereo(samples_left, samples_right):
    return np.stack([samples_left, samples_right], axis=1).astype(np.float32)


def tone(samples, amplitude=0.5):
    return (np.ones(samples, dtype=np.float32) * amplitude).astype(np.float32)


def quiet(samples):
    """Return a near-silent block that still reads as "no signal"."""
    return (np.random.default_rng(7).normal(0.0, 1e-5, samples)).astype(np.float32)


def burst(samples, amplitude=0.5, seed=11):
    """Return speech-like audio: a tone modulated by a slow envelope."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 0.05, samples).astype(np.float32)
    envelope = 0.15 + 0.85 * np.sin(np.linspace(0.0, 6.0 * np.pi, samples)) ** 2
    return ((amplitude * envelope * 0.5) + noise * envelope).astype(np.float32)


def block_floor(block, reference=None):
    """Recording-wide floor for a two-channel block, as dominant_channel wants."""
    return diarization.channel_noise_floors(block if reference is None else reference)


def test_channel_marker_path_appends_suffix_to_audio_name():
    assert diarization.channel_marker_path("/tmp/meeting.wav").name == (
        "meeting.wav.channels.json"
    )


def test_write_channel_marker_records_the_stereo_layout(tmp_path):
    audio = tmp_path / "meeting.wav"

    marker = diarization.write_channel_marker(str(audio))

    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload == {
        "version": diarization.CHANNEL_LAYOUT_VERSION,
        "left": "REMOTE",
        "right": "ME",
    }
    assert diarization.has_channel_marker(str(audio)) is True


def test_has_channel_marker_is_false_without_a_marker(tmp_path):
    assert diarization.has_channel_marker(str(tmp_path / "meeting.wav")) is False


def test_read_channel_audio_rejects_mono(tmp_path):
    audio = write_wav(tmp_path / "mono.wav", tone(1600), channels=1)

    with pytest.raises(diarization.DiarizationError, match="stereo"):
        diarization.read_channel_audio(audio)


def test_read_channel_audio_rejects_unreadable_file(tmp_path):
    with pytest.raises(diarization.DiarizationError, match="cannot read"):
        diarization.read_channel_audio(str(tmp_path / "missing.wav"))


def test_read_channel_audio_scales_to_unit_range(tmp_path):
    audio = write_wav(tmp_path / "stereo.wav", stereo(tone(1600, 0.5), tone(1600, 0.25)))

    frames, sample_rate = diarization.read_channel_audio(audio)

    assert sample_rate == 16000
    assert frames.shape == (1600, 2)
    assert frames[:, 0].max() == pytest.approx(0.5, abs=1e-4)
    assert frames[:, 1].max() == pytest.approx(0.25, abs=1e-4)


def test_dominant_channel_picks_the_desktop_channel():
    frames = stereo(burst(1600), quiet(1600))

    assert diarization.dominant_channel(frames, block_floor(frames)) == "REMOTE"


def test_dominant_channel_picks_the_microphone_channel():
    frames = stereo(quiet(1600), burst(1600))

    assert diarization.dominant_channel(frames, block_floor(frames)) == "ME"


def test_dominant_channel_returns_none_when_both_channels_match():
    # Two independent talkers at similar level, as in a double-talk moment.
    frames = stereo(burst(1600, 0.5, 1), burst(1600, 0.5, 2))

    assert diarization.dominant_channel(frames, block_floor(frames)) is None


def test_dominant_channel_returns_none_for_silence():
    frames = stereo(np.zeros(1600, dtype=np.float32), np.zeros(1600, dtype=np.float32))

    assert diarization.dominant_channel(frames, block_floor(frames)) is None


def test_attribute_segments_labels_each_segment_by_channel(tmp_path):
    desktop = np.concatenate([burst(8000), quiet(8000)])
    microphone = np.concatenate([quiet(8000), burst(8000)])
    audio = write_wav(tmp_path / "stereo.wav", stereo(desktop, microphone))

    attribution = diarization.attribute_segments(audio, [(0.0, 0.5), (0.5, 1.0)])

    assert attribution.labels == ("REMOTE", "ME")
    assert attribution.segment_labels == ["REMOTE", "ME"]
    assert attribution.available is True


def test_attribute_segments_leaves_ambiguous_audio_unlabelled(tmp_path):
    left = burst(16000, 0.5, 1)
    right = burst(16000, 0.5, 2)
    audio = write_wav(tmp_path / "stereo.wav", stereo(left, right))

    attribution = diarization.attribute_segments(audio, [(0.0, 1.0)])

    assert attribution.segment_labels == [None]


def test_attribute_segments_skips_segments_shorter_than_one_frame(tmp_path):
    audio = write_wav(tmp_path / "stereo.wav", stereo(burst(16000), quiet(16000)))

    attribution = diarization.attribute_segments(audio, [(0.0, 0.01)])

    assert attribution.segment_labels == [None]