# Changelog

All notable changes to Caramel-2 + Custom Voice. Versions follow the upstream model; this
fork's own changes are listed under the fork release.

## 2.0.0+custom-voice.2 (2026-12-17)

### Added

- `GUIDE.md`: setup, command line, Python, web page, tones, paragraphs, custom voices,
  voice management, benchmarks, how the project was built, layout and troubleshooting.
- `docs/FINDINGS.md`: everything measured and learned: architecture (distilled from
  VoxCPM2, vocoder identical to the VoxCPM2 VAE decoder), where the time goes, kept and
  rejected speed ideas, upstream PRs #5 and #6 compared, voice quality and the rasp sweep,
  model size, how voices work, gotchas and next ideas.
- `tools/paragraph.py`: speak a paragraph sentence by sentence and join the takes; several
  voices and tones in one run; WAV or MP3 output.
- `tools/voice/manage_voices.py`: `list`, `rename`, `remove` custom voices (rename rewrites
  the tensor names inside the file too).
- `tools/bench/latency.py`: latency, memory and output-equivalence benchmark with saved
  references.
- `tools/bench/ab.py`: interleaved A/B timing of two checkouts in fresh processes.
- `tools/bench/voice_metrics.py`: clarity, vocal fry, high-band noise and breathiness
  proxies for audio files.

### Changed

- `.gitignore`: benchmark output folders under `tools/bench/`.

## 2.0.0+custom-voice.1 (2026-12-17)

Based on upstream Caramel-2 at commit `f44268e`.

### Added

- **Custom voices.** `caramel.py` loads every `weights/voice-<name>.safetensors` next to the
  two built-in voices. `--voice` and the web page list them automatically.
- **Voice tool** in `tools/voice/`:
  - `encode_reference.py` turns a recording into audio latents with the VoxCPM2 audio
    encoder. It normalizes loudness to -20 LUFS (peak capped at -1 dBFS), trims silence at
    the ends, and can cut to `--max-seconds`.
  - `build_voice.py` builds the voice prefix (`[103] reference patches [104]`, the layout the
    built-in voices use) and saves the voice file. It refuses built-in names, refuses to
    overwrite without `--force`, and prints timbre similarity to the installed voices.
  - `audio_vae_v2.py`, vendored unmodified from OpenBMB/VoxCPM (Apache-2.0).
- `docs/performance.md` with the measurements behind every change here, including what was
  tried and rejected.

### Changed

- **File output is vocoded in 2-patch (320 ms) chunks while the model is still generating,**
  instead of all at once at the end. Each chunk carries convolution state like `stream()`
  does, and is queued asynchronously. Faster, and peak memory drops from about 5.4 GB to
  about 3 GB. Waveform before mastering differs from a one-shot decode by at most 1.5e-4,
  the same as `stream()` already does. Set `engine.vocoder_chunk = 0` for the old path.
- **Rotary position embedding runs as one Metal kernel per tensor** instead of about ten
  small ops. Output is bitwise identical (same table, same float32 operations in the same
  order). Falls back to the original code when Metal is not available.

### Performance

Median of interleaved runs, M5 Pro, 16 flow steps, against upstream:

| case | upstream | this fork |
| --- | ---: | ---: |
| short line, `--best-of 1` | 1.504 s | 1.357 s |
| long line, `--best-of 1` | 4.250 s | 3.905 s |
| short line, default four takes | 2.719 s | 2.318 s |
| long line, default four takes | 8.488 s | 7.169 s |
| streaming, long line, total | 1.706 s | 1.614 s |

Streaming time to first audio is unchanged at about 0.06 s.

### Not changed

- Model weights, built-in voices, default settings and the public API (`CaramelEngine.generate`,
  `CaramelEngine.stream`, CLI flags) are the same as upstream.
- Built-in voice output is bitwise identical to upstream before the chunked vocoder, and
  within 1.5e-4 after it (before mastering).
