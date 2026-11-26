# Speaker Diarization (Phase 2) - Implementation Plan

**Status:** Planned. Not started. Phase 1 (speaker channel labels) is implemented; this document covers the step that tells remote participants apart.

**Scope:** offline, local-only acoustic speaker diarization for recordings made by `record_meeting.sh`, integrated into the existing `transcribe.py` pipeline without breaking the unlabelled or channel-labelled paths.

---

## 1. Why Phase 1 is not enough

Phase 1 labels each transcript segment `[ME]` or `[REMOTE]` by comparing the
two recorded channels. That answers "is this the local user or the meeting
audio", and nothing more. Every remote participant collapses into `REMOTE`.

Phase 2 answers "which remote participant", producing labels such as
`REMOTE_1`, `REMOTE_2`, `REMOTE_3` with a stable mapping per recording.
It does not produce names. Names remain a manual or enrolment step
(section 7).

## 2. Goals and non-goals

**Goals**

- Split `REMOTE` into `REMOTE_n` when the recording is stereo and a
  diarization backend is available.
- Keep the privacy boundary: no network at inference time, model download is a
  one-off explicit step, audio never leaves the machine.
- Degrade gracefully: no backend, no model, or mono audio keeps today's output.
- Stay inside the local dependency and runtime budget (section 3).

**Non-goals**

- Real names. Diarization clusters voices, it does not identify people.
- Overlap resolution beyond what the segmentation model already emits.
- Streaming or live diarization during recording.
- Replacing Phase 1. `[ME]` stays as-is; Phase 2 only refines `REMOTE`.

## 3. Recommended backend, and why

Three candidates were evaluated against this repository's constraints
(Python 3.14, no torch in `whisper_env`, 12 CPU cores, AMD gfx1103 iGPU with a
broken rocBLAS path, Docker images that must stay buildable).

| Option | Extra dependency | Model download | Token / gating | CPU cost | Verdict |
|---|---|---|---|---|---|
| `sherpa-onnx` | `sherpa-onnx` wheel (core only, onnxruntime already present) | ~7 MB segmentation + ~7 MB embedding | none | fast (RTF well below 1) | **Recommended** |
| `pyannote.audio` 4.0 + `community-1` | `torch` (multi-GB), `pyannote.audio` | 33.7 MB weights | HF account + accepted conditions | ~1x realtime on CPU | Fallback only |
| `whisperx` | `torch`, `pyannote.audio`, `pandas`, `nltk`, `omegaconf` | as above | as above | as above | Rejected: replaces the transcription stage we already own |

Reasons for `sherpa-onnx`:

- No `torch`. The venv is Python 3.14 with no torch.
- No Hugging Face token and no gated model. The pyannote weights are gated and
  CC-BY-4.0; sherpa-onnx ships an ONNX export of `pyannote/segmentation-3.0`
  (MIT) plus a 3D-Speaker embedding model, both downloadable without auth.
- Small, pinned, checksum-verifiable model files, matching how
  `lib/whisper_cpp.py` already pins `ggml-small.bin` by SHA256.
- Pure CPU, so the AMD iGPU and the CUDA-oriented Docker targets are untouched.

Two claims must be verified before the plan is trusted, not assumed:

- `onnxruntime` is in the venv only because `faster-whisper` requires it.
  `sherpa-onnx` 2.x is split into `sherpa-onnx` plus `sherpa-onnx-core` and
  ships its own native runtime, so treat it as a fresh native dependency and
  measure the wheel before claiming reuse.
- The 3D-Speaker embedding model licence is the subject of an open upstream
  discussion (sherpa-onnx #3939, September 2026). Confirm it before shipping.

"Do nothing" is a legitimate outcome. Phase 1 has never been run on a real
stereo recording, and Phase 2 is only worth building if real meetings regularly
have two or more remote participants. Step 0 below decides this.

Fallback rule: if `sherpa-onnx` or its models are missing, Phase 2 is skipped
and Phase 1 output is kept. `pyannote.audio` is a documented alternative for a
future machine with a working GPU, not a second dependency to carry now.
## 4. Architecture

Two new modules, one orchestration change, no change to the audio boundary.

```text
record_meeting.sh (stereo, unchanged)
        |
        v
transcribe.py
  1. transcription.transcribe_audio_auto   -> segments + Phase 1 labels
  2. diarization.attribute_segments        -> [ME] / [REMOTE] / None   (Phase 1)
  3. diarization2.diarize_remote           -> REMOTE_n per segment      (Phase 2, new)
  4. transcription.format_transcript_line  -> "[ts -> ts]  [REMOTE_1] text"
  5. report + analysis                     -> label-aware prompt (Step 5)
```

### 4.1 `lib/diarization2.py` (new)

Responsibility: map each segment to a speaker cluster using an ONNX
segmentation model plus an embedding model. It reads no audio itself beyond
what `lib/diarization.read_channel_audio` already provides: the caller passes
the mono float32 array for the left (desktop) channel, and the `(start, end)`
spans Phase 1 produced.

Public surface:

```python
@dataclass(frozen=True)
class DiarizationResult:
    labels: tuple[str, ...]                  # ("REMOTE_1", "REMOTE_2", ...)
    segment_speakers: list[str | None]       # parallel to input segments

class DiarizationUnavailable(RuntimeError): ...

def is_available() -> bool: ...              # import + model presence, no side effects
def diarize_remote(
    channel: "np.ndarray",                   # mono float32, 16 kHz, left channel
    segments: list[tuple[float, float]],
    *,
    num_speakers: int | None = None,         # exact count, or None for threshold
    threshold: float = 0.7,                  # clustering threshold when count is None
) -> DiarizationResult: ...
```

Rules:

- `is_available()` returns False when `sherpa_onnx` is not importable or the
  model directory is absent. It never downloads.
- `diarize_remote` raises `DiarizationUnavailable` only for configuration
  problems; inference errors are caught by the caller and downgraded.
- sherpa-onnx has no min/max speaker count. `OfflineSpeakerDiarizationConfig`
  exposes `FastClusteringConfig(num_clusters=N or -1, threshold=...)`, so the
  plan uses an optional exact `num_speakers` (CLI flag or env var) and
  threshold clustering otherwise. The pyannote-style clamp is not available.
- After clustering, a sanity check rejects an absurd cluster count (for example
  more than 8, or more clusters than the file has minutes) and falls back to
  unrefined `REMOTE` for the whole file rather than emitting noise.
- Output labels are `REMOTE_1`-based (`REMOTE_1`, `REMOTE_2`, ...), refining
  Phase 1's `REMOTE` and keeping one vocabulary. `SPEAKER_nn` was rejected
  because it throws away the "remote" meaning the prompt and the reader rely
  on, and would collide with a future pyannote path.

### 4.2 `lib/diarization_models.py` (new)

Responsibility: resolve, download once, and checksum-verify the two ONNX
files, following the `lib/whisper_cpp.ensure_model` pattern:

- Cache root `TRANSCRIBER_DIARIZATION_CACHE_DIR`, default
  `$XDG_CACHE_HOME/transcriber/diarization`, plus a
  `TRANSCRIBER_DIARIZATION_MODEL_DIR` override for a pre-populated directory,
  matching the `TRANSCRIBER_WHISPER_CPP_MODEL_PATH` pattern.
- `ensure_model` in `lib/whisper_cpp.py` uses `hf_hub_download` with a pinned
  revision, and sherpa's models are published as GitHub-release `.tar.bz2`
  archives. Prefer the `csukuangfj` Hugging Face mirrors with
  `hf_hub_download` for consistency with existing code; pin revision and
  SHA256 for the extracted `.onnx` files.
- A marker file written only after a successful checksum, so a partial download
  is never trusted.
- `ensure_models()` is the only function that touches the network, and only when
  the cache is empty. Tests mock the transport actually used, not an assumed
  `urllib`.

### 4.3 `lib/transcription.py` change

The hook goes inside `segment_speakers`, not in `transcribe_audio_auto`. On the
faster-whisper path lines are built inside `transcribe_audio`
(`lib/transcription.py:265`), which `transcribe_audio_auto` only reaches
through `_faster_whisper_fallback`; a hook in `transcribe_audio_auto` would
never run for the default backend. `segment_speakers` is the one function both
backends already call (lines 265 and 363), so it is the correct seam, exactly
as Phase 1 did it.

```python
def segment_speakers(audio_path, segments):
    labels = phase1_channel_labels(audio_path, segments)
    return refine_remote_speakers(audio_path, segments, labels)
```

`refine_remote_speakers` keeps every `ME` and `None` untouched, replaces each
`REMOTE` with a `REMOTE_n` when Phase 2 succeeds, and returns the input
unchanged on any failure. This keeps the "no labels means byte-identical
output" promise intact.

### 4.4 `transcribe.py`, report, and prompt

`describe_speakers` generalises with a `REMOTE_n -> "participant N"` entry, and
the `Speakers:` line follows automatically. The prompt does **not**:
`LABELLED_ANALYSIS_SYSTEM_PROMPT` and `speaker_note` in
`lib/analysis/prompt.py` hardcode `[ME]` and `[REMOTE]`, so Step 5 must make
that wording label-set aware. `_content_words` already strips any `[LABEL]`, so
grounding needs no change.

## 5. Data and state

No schema or database change. New on-disk state is limited to:

| Path | Written by | Read by | Notes |
|---|---|---|---|
| `<name>.wav.channels.json` | `record_meeting.sh` | Phase 1 | already shipped |
| `$CACHE/transcriber/diarization/<file>.onnx` | `diarization_models` | Phase 2 | pinned + checksum |
| `$CACHE/transcriber/diarization/<file>.sha256` | `diarization_models` | Phase 2 | marker, written last |

Transcript line grammar is unchanged and stays parseable:

```text
[HH:MM:SS.xx -> HH:MM:SS.xx]  [REMOTE_1] text
```

`lib/report.build_transcript_body` strips only the leading timestamp, so the
speaker prefix reaches the analysis model, which is intended.

## 6. Execution sequence

Each step is a RED -> GREEN -> REFACTOR cycle with its own tests. No step
writes production code before its failing test exists.

**Step 0 - Measurement spike (no production code)**
Record one real stereo meeting, transcribe it, and confirm Phase 1 labels look
sane and the thresholds hold. Then run sherpa-onnx once on that file's left
channel in a throwaway script and record wall time, cluster count, wheel size,
and the two model file sizes. Proceed only if the spike passes; otherwise stop
and keep Phase 1.

**Step 1 - Model resolution (no inference)**
`lib/diarization_models.py` plus tests that mock `urllib` and the filesystem.
Deliverable: `ensure_models()` returns two verified paths, or raises a typed
error. No network in tests.

**Step 2 - Diarization core**
`lib/diarization2.py` with `is_available`, `diarize_remote`, and the
`min_speakers`/`max_speakers` clamp. Tests inject a fake `sherpa_onnx` module
via `monkeypatch.setitem(sys.modules, ...)` and synthetic spans; no real model,
no real audio.

**Step 3 - Refinement hook**
`refine_remote_speakers` in `lib/transcription.py` with four tests:
labels applied, `ME` preserved, `None` preserved, backend failure returns input.

**Step 4 - End-to-end wiring**
`transcribe_audio_auto` calls the hook for both backends. Test asserts a
labelled transcript when the fake diarizer is present and the old output when it
is absent.

**Step 5 - Metadata and prompt**
Extend `describe_speakers`, then rewrite `LABELLED_ANALYSIS_SYSTEM_PROMPT` and
`speaker_note` so they describe the label set actually present (`[ME]` plus
`[REMOTE]` on a Phase 1 file, `[ME]` plus `[REMOTE_n]` on a Phase 2 file).
Assert the `Speakers:` line and both prompt variants.

**Step 6 - Dependency and container surface**
`requirements.txt`, `requirements-docker.lock` (pin both `sherpa-onnx` and
`sherpa-onnx-core`), `Dockerfile`, the cache volume in
`docker-run-transcribe.sh`, and the new env names in its `pass_env_if_set`
list. Both image targets must rebuild together.

**Step 7 - Documentation**
README section, this document's status, and a troubleshooting entry for "Phase 2
silently did nothing".

## 7. Naming and the manual mapping

Diarization emits `REMOTE_1`, `REMOTE_2`, and so on. Turning that into a person
is deliberately out of scope for the pipeline and cheap to do by hand:

- A per-recording sidecar `<name>.speakers.json`, e.g.
  `{"REMOTE_1": "Dino", "REMOTE_2": "Nelson"}`, read at report time if present.
  Unknown ids fall back to `REMOTE_n`.
- Optional future enrolment: one 10-second clip per person, compared by cosine
  similarity against the same embedding model. Not in this plan; the sidecar is
  enough and keeps the pipeline deterministic.

## 8. Failure modes and mitigations

| Failure | Effect | Mitigation |
|---|---|---|
| `sherpa-onnx` not installed | Phase 2 skipped | `is_available()` false, Phase 1 output kept |
| Models absent, cache empty | Download attempt, then skip on failure | typed error, caught, Phase 1 kept |
| Mono recording or no marker | Phase 2 skipped | Phase 1 already returns all `None` |
| Two remote voices sound alike | merged cluster | expected; document it, do not fake a split |
| Double-talk | unstable cluster count | bounded `max_speakers`, segment-level fallback to `None` |
| Very short meeting | too few embeddings | `min_speakers` clamp, single cluster is a valid result |
| Docker rebuild breaks a target | image unusable | lockfile pin, both targets rebuilt and smoke-tested together |

## 9. Performance budget

- Model download: order of 15 MB total, one time. Unverified; Step 0 measures
  the real sizes.
- Inference: CPU only, ONNX. Step 0 measures wall time on this box; the
  pyannote-on-CPU figure of roughly 1x real time is the pessimistic bound, not a
  promise.
- Memory: two small ONNX sessions, no torch.
- Disk: stereo WAV already doubles recording size (about 230 MB per hour); Phase
  2 adds no audio copies.

## 10. Test strategy

- Unit: everything above, with `sherpa_onnx` faked, `urllib` faked, and
  `tmp_path` audio. No real model, no real recording, no network, matching the
  existing rule that tests mock Whisper, GPU, filesystem, and audio boundaries.
- Regression: the Phase 1 suite must stay green unchanged; the unlabelled path
  must stay byte-identical.
- Manual, once, by the user: record a short stereo meeting, run
  `transcribe.py`, confirm the `REMOTE_n` counts look sane, then tune
  `min_speakers`/`max_speakers` if needed.

## 11. Rollback

Phase 2 is additive and removable in one step:

1. `pip uninstall sherpa-onnx` (or drop it from `requirements.txt`).
2. Delete `$CACHE/transcriber/diarization`.
3. Revert the `refine_remote_speakers` call in `lib/transcription.py`.

Phase 1 and the unlabelled path are untouched by the rollback. No stored
transcript becomes invalid, because the line grammar is unchanged.

## 12. Resolved decisions and open questions

Resolved:

1. Diarize the **left (desktop) channel only**, over the whole file, then map
   clusters to `REMOTE` segments by maximum overlap. Reuse
   `diarization.read_channel_audio(...)[0][:, 0]`. A mono downmix would add the
   local voice as an extra cluster plus whatever leaks into the microphone.
2. Labels are `REMOTE_n`, not `SPEAKER_nn`.
3. Speaker count is an optional exact `num_speakers`, otherwise threshold
   clustering with a sanity fallback.

Still open:

4. Is `REMOTE_n` plus the manual sidecar acceptable for the first release, or is
   enrolment required?
5. Does the Docker image need Phase 2 in the first release, or is the native
   path enough?
