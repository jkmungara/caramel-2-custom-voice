# Findings

Everything we learned and measured while making Caramel-2 + Custom Voice: how the model is
built, where the time goes, what made it faster, what did not, voice quality, model size, and
how custom voices work. Numbers are from an Apple M5 Pro (64 GB), MLX 0.32.5, unless stated.

Contents

1. [How Caramel-2 is built](#1-how-caramel-2-is-built)
2. [How we measured](#2-how-we-measured)
3. [Baseline speed](#3-baseline-speed)
4. [Where the time goes](#4-where-the-time-goes)
5. [Speed changes kept](#5-speed-changes-kept)
6. [Speed ideas rejected](#6-speed-ideas-rejected)
7. [Upstream pull requests compared](#7-upstream-pull-requests-compared)
8. [Final speed result](#8-final-speed-result)
9. [Voice quality and the "rasp"](#9-voice-quality-and-the-rasp)
10. [Model size](#10-model-size)
11. [Custom voices: how they work](#11-custom-voices-how-they-work)
12. [Custom voices: what we built and observed](#12-custom-voices-what-we-built-and-observed)
13. [Gotchas](#13-gotchas)
14. [Ideas not done yet](#14-ideas-not-done-yet)

---

## 1. How Caramel-2 is built

Caramel-2 is distilled from **VoxCPM2** by OpenBMB (the upstream NOTICE says so, and the
configs and weights confirm it).

| part | Caramel-2 | VoxCPM2 |
| --- | --- | --- |
| base LM | 14 layers, hidden 2048, MLP 3072 | 28 layers, hidden 2048, MLP 6144 |
| residual LM | 4 layers, no RoPE | 8 layers, no RoPE |
| patch encoder / flow decoder | 12 layers each, hidden 1024 | same |
| vocabulary | 73,448 | same |
| patch | 4 latent frames, 64 dims | same |
| FSQ bottleneck | 512 dims, scale 9 | same |
| vocoder | rates `[8, 6, 5, 2, 2, 2]`, 48 kHz | VoxCPM2 audio VAE decoder, same rates |

Module names in `caramel.py` (`base_lm`, `residual_lm`, `feat_encoder`, `fsq_layer`,
`lm_to_dit_proj`, `stop_head`, ...) are the same as in VoxCPM.

**The vocoder is the VoxCPM2 audio VAE decoder, with identical weights.** After resolving
weight-norm, the VoxCPM2 decoder weights match `vocoder.safetensors` to about 1e-7 (float
rounding). This is what makes custom voices possible: the public VoxCPM2 *encoder* produces
latents Caramel-2 can use.

Generation per patch (one patch = 4 frames = 7,680 samples = 160 ms at 48 kHz):

1. Flow decoder (a small diffusion transformer) turns noise into a patch of latents in
   `steps - 1` evaluations (the first scheduled step is skipped), with classifier-free
   guidance computed as a batch of 2. Default 16 steps = 15 evaluations; streaming uses 7
   steps = 6 evaluations.
2. The patch goes through the patch encoder, the base LM, FSQ and the residual LM (one
   autoregressive step), which also predicts whether to stop.
3. The new patch is fed back as conditioning for the next one, so small numeric changes
   anywhere change everything after them.

`best_of=4` (the default) runs four takes in one batch from one shared prefix and keeps the
one with the best clarity / speaker / pace score.

## 2. How we measured

- **Fixed texts**: a 5-word "short" line and a 32-word "long" line, `best_of` 1 and 4, plus
  streaming. Median and p95 of 8 warm runs, plus the first (cold) request.
- **Output equivalence**: upstream output is **bitwise reproducible** run to run, so every
  change was checked against saved reference outputs (max |diff|, bitwise equal or not).
- **Interleaved A/B in fresh processes.** The Mac throttled during long sessions (the same
  code slowed from 4.2 s to 5.1 s on the long line). So decisions use A, B, A, B, ... runs
  at the same time, never numbers from different hours.
- **Compare before mastering.** The mastering step runs an Opus encode/decode round trip;
  even 1e-5 of noise turns into about 25 dB SNR difference in the final file. So waveform
  comparisons are made on the vocoder output, before mastering.

Tools: `tools/bench/latency.py`, `tools/bench/ab.py` (see [GUIDE.md](../GUIDE.md)).

## 3. Baseline speed

Upstream code, warm, median of 8:

| case | audio | time | real-time factor |
| --- | ---: | ---: | ---: |
| short, `best_of=1` | 4.5 s | 1.454 s | 0.32 |
| long, `best_of=1` | 13.3 s | 4.209 s | 0.32 |
| short, `best_of=4` | 3.8 s | 2.738 s | 0.71 |
| long, `best_of=4` | 13.4 s | 8.523 s | 0.63 |
| streaming short / long, first audio | | 0.056 / 0.061 s | |
| streaming short / long, total | 5.0 / 10.6 s | 0.776 / 1.651 s | 0.16 |

Model load 0.19 s, first request 1.50 s, peak memory 5.46 GB.

## 4. Where the time goes

Per 160 ms patch, about **42 ms**:

| stage | time |
| --- | ---: |
| flow decoder, 15 evaluations x ~2.3 ms | ~34.5 ms (80%) |
| autoregressive step | ~7 ms |

After the last patch (one take): vocoder ~0.17 s, mastering ~0.11 s, scoring 0.04 s (4 takes).
With 4 takes the one-shot vocoder took ~0.77 s.

The flow step is **GPU-bound**: synchronous 2.49 ms vs pipelined 2.29 ms per step, so Python
launch overhead is small. Its ~400 MB of weights at ~2.3 ms is about 175 GB/s, partly
bandwidth-bound and partly kernel-count-bound (about 15 kernels per layer on 11 tokens).

## 5. Speed changes kept

### Chunked vocoder during generation

File output used to be vocoded in one shot after the last patch. Now each take is vocoded
in 2-patch chunks as patches arrive, carrying convolution state the way `stream()` does, and
each chunk is queued with `mx.async_eval`.

- Output: before mastering, max diff vs one-shot 7e-5 to 1.5e-4, same length. `stream()`
  already differs from one-shot by up to 9e-5, so this is within the existing tolerance.
- Speed: `best_of=1` -6 to -7%, `best_of=4` -11 to -14%.
- Memory: peak 5.46 GB -> about 3 GB.
- Most of the gain comes from chunking itself (the one-shot decode holds large intermediate
  tensors and syncs every block), not from overlapping with generation (see section 7).
- A separate GPU stream for the vocoder was tried first and dropped: no extra gain, and it
  may have slowed `stream()` slightly.

### RoPE as one Metal kernel per tensor

Rotary position embedding was about ten small ops per tensor (casts, slices, negate,
concatenate, multiplies, add). It is now one `mx.fast.metal_kernel` per tensor that reads the
same cos/sin table and does the same float32 multiply-add in the same order.

- Output: **bitwise identical**, checked on eager and compiled paths, prefill, decode step
  and flow shapes, and on all six reference outputs.
- One thread per element gave no gain; **one thread per rotation pair** did: flow step
  2.73 -> 2.52 ms (-7.6%), AR step 8.55 -> 8.24 ms (-3.6%).
- End to end: long `best_of=1` -5 to -11%.

## 6. Speed ideas rejected

| idea | why rejected |
| --- | --- |
| Warm-up at engine load | First request 1.46 s vs 1.50 / 1.53 s baseline: noise. Load +0.25 s. The one 7 s cold start we saw was the first-ever Metal shader compile on this Mac, which macOS caches afterwards. |
| `mx.fast.rope` | Flow step ~5% faster, but it computes angles in a different order: ~2e-5 of elements differ by one bf16 ulp, and the AR loop turns that into a different take (13.28 s -> 11.36 s of audio for the same seed). |
| `mx.slice_update` KV cache | No difference from `mx.where` (7.19 / 7.21 ms vs 7.30 / 6.99 ms). Inside the compiled graph both seem to update in place. |
| Compile the whole 15-step flow loop as one graph | Slower: 38 ms vs 34.5 ms per patch. |
| Batch the vocoder over the 4 takes | Same output, slower (0.82 s vs 0.59 s): compute-bound, padding adds work. |
| fp16 / bf16 vocoder | No speed gain (0.13 s vs 0.12 s), and 40-45 dB SNR loss. |
| Larger MLX cache limit | Within noise. |
| 8-bit / 4-bit quantization | 8-bit ~10%, 4-bit ~25% faster, but output changes (4-bit made the same line 5.4 s instead of 4.2 s). Not used by decision. |
| Attend only to valid KV entries | AR step with 4 takes: 7.7 ms at cache 512, 9.9 ms at 2048; with 1 take flat. Default short text uses 512, so at most ~3%. Not implemented; worth it only for long text with 4 takes. |

## 7. Upstream pull requests compared

- **[naklecha/caramel-2#6](https://github.com/naklecha/caramel-2/pull/6)**: 4-line change, decodes in 320 ms chunks *after*
  generation. Measured against our chunked vocoder (interleaved, 2 trials):

  | case | upstream | PR #6 | ours |
  | --- | ---: | ---: | ---: |
  | short, 1 take | 1.600 s / 3.58 GB | 1.406 s / 2.78 GB | 1.422 s / 2.79 GB |
  | long, 1 take | 4.275 s / 5.35 GB | 4.079 s / 2.78 GB | 4.121 s / 2.79 GB |
  | short, 4 takes | 2.776 s / 3.58 GB | 2.577 s / 2.78 GB | 2.674 s / 3.05 GB |
  | long, 4 takes | 8.417 s / 5.46 GB | 8.184 s / 2.78 GB | 7.829 s / 3.06 GB |

  Same output. Speed is a tie; PR #6 uses less memory with 4 takes. It is the simpler choice.
- **[naklecha/caramel-2#5](https://github.com/naklecha/caramel-2/pull/5)**: fused Snake + depthwise-conv Metal kernel and
  matmul-based upsampling for the vocoder (reported 309 -> 51 ms for 3.5 s of audio on an
  M1 Pro, 108-122 dB SNR), `slice_update` KV cache, compiled projections, skipping the
  final unused AR step, and lower streaming first-audio latency. Not merged into this fork;
  its vocoder kernel is the most promising remaining speed idea.

## 8. Final speed result

Upstream vs this fork, 3 interleaved trials, median:

| case | upstream | this fork | per-trial change |
| --- | ---: | ---: | --- |
| short, 1 take | 1.504 s | 1.357 s | -9.7, -7.2, -10.4% |
| long, 1 take | 4.250 s | 3.905 s | -8.1, -10.3, -7.1% |
| short, 4 takes | 2.719 s | 2.318 s | -18.3, -15.0, -14.2% |
| long, 4 takes | 8.488 s | 7.169 s | -16.9, -14.4, -15.5% |
| streaming, long, total | 1.706 s | 1.614 s | -7.7, -6.1, 0.0% |

Streaming first audio stays ~0.06 s.

## 9. Voice quality and the "rasp"

**The rasp comes from generation, not from mastering.** The same take with the current
mastering, mastering without the Opus round trip, and no processing at all measured almost
the same (HNR 0.711 / 0.708 / 0.717 female, 0.627 / 0.627 / 0.634 male).

**Single takes vary a lot**, and `best_of=4` already filters rough ones: one female single
take measured HNR 0.458 vs 0.711 for the selected best of four.

**Multi-seed sweep**, `best_of=1`, 4 lines x 6 seeds = 24 takes per setting:

| setting | HNR mean | worst-10% HNR | fry | flatness 1-4 kHz |
| --- | ---: | ---: | ---: | ---: |
| default `cosine125_180`, 16 steps | 0.650 | 0.493 | 0.017 | 0.130 |
| `flat125` | 0.661 | 0.540 | 0.026 | 0.136 |
| `linear120_185` | 0.663 | 0.564 | 0.015 | 0.128 |
| **`cosine130_185`** | **0.679** | **0.574** | **0.013** | **0.120** |
| 24 steps | 0.664 | 0.555 | 0.016 | 0.119 |
| 32 steps | 0.661 | 0.544 | 0.013 | 0.121 |

`--schedule cosine130_185` is the best proxy result at no extra cost; more steps do not help.
With 4 takes, all four test lines improved (biggest: male 0.627 -> 0.688). These are proxy
metrics, not a listening test or a word-error check, so the default is unchanged.

Tool: `tools/bench/voice_metrics.py`.

## 10. Model size

| file | size | notes |
| --- | ---: | --- |
| `model.safetensors` | 2,201.7 MB | bf16, shared by every voice |
| `vocoder.safetensors` | 182.9 MB | float32 |
| `voices.safetensors` | 1.8 MB | both built-in voices |

- Removing the male voice saves **0.66 MB** (0.03%): a voice is only a cached prefix.
- The token embedding is 301 MB (73,448 x 2048). Keeping only tokens English text uses
  could save 200 MB or more, bitwise identical for kept tokens; risk is unusual input.
- All 415 model tensors are used (strict load). No speed gain from shrinking either way.

## 11. Custom voices: how they work

A voice is **the attention cache of a reference prefix**, stored as `<name>.bk/.bv` (base LM,
14 layers), `<name>.rk/.rv` (residual LM, 4 layers) and a 64-dim `<name>.vec` (average
latent, used by candidate scoring). Text then follows the prefix.

Prefix layout, the same as VoxCPM2's "reference-only" mode:

    [token 103]  reference-audio patches  [token 104]

- Text positions use the token embedding; audio positions use the patch encoder.
- The base LM output is FSQ-quantized at audio positions.
- The residual LM input is the base output fused with the audio embedding.

**Verified**: position 0 depends only on its own token, so its keys can be computed exactly.
Token 103 matches both built-in voices at position 0 to 0.004 (bf16 rounding); tokens 1, 101
and 104 are off by 8 or more. The built-in female prefix is 61 positions (59 patches, ~9.4 s
of reference audio), the male 36 (~5.4 s).

Building a voice:

1. Decode the recording to 16 kHz mono (the VoxCPM2 encoder's rate), normalize loudness to
   -20 LUFS (peak capped at -1 dBFS), trim silence at the ends.
2. Left-pad to whole patches (2,560 samples) and run the VoxCPM2 encoder -> (patches, 4, 64).
3. Run the prefix through Caramel-2's base and residual LM and save the caches.

Re-encoding the same recording reproduces the voice (similarity 0.955 to the first build).

## 12. Custom voices: what we built and observed

- **Loudness matters.** One recording came in at -36.5 LUFS, 16 dB quieter than the others.
  Encoding it unnormalized would also break silence trimming, so the tool now normalizes
  every recording to -20 LUFS. Clean recordings (digital silence between words) can take
  a large gain without adding hiss.
- **Length.** 5-10 s works; 5 s is the low end and may vary more between takes. A longer
  reference (18 s) also works but each line does slightly more work.
- **Speaker match** (cosine of average latents): generated lines of a custom voice measured
  0.69-0.75 to their own reference vs 0.26-0.48 to the built-in female. Voices from
  different people mostly measured 0.1-0.6 to each other; similar-sounding voices 0.7-0.9.
  It averages timbre, so it cannot separate very similar voices.
- **Pace follows the reference.** A slower speaker gives longer audio for the same text.
- **Consent.** Only build voices from people who agreed. Voice-library previews (for
  example from ElevenLabs) are licensed for that platform; check their terms before using
  them elsewhere. Recordings of a professional's commercial voice were not used.

## 13. Gotchas

- `generate(output=Path("sub/x.wav"))` keeps only the file name and saves to `generations/`.
  Pass an absolute path to save elsewhere.
- In zsh/bash, `NAME=value && cmd` does not pass `NAME` to `cmd`; use `NAME=value cmd`
  (or `export`). `tools/voice/manage_voices.py` avoids this.
- A warm-up in the one-shot CLI only adds work; compile happens once per process anyway.
- Any change that alters numbers even by one bf16 ulp gives a different take for the same
  seed, because patches feed back into the AR loop. Lossy changes need distribution-level
  quality checks (many lines and seeds), not same-seed comparisons.
- Long text causes more mistakes (upstream: long replies have 59% of errors). Generate one
  to three sentences at a time; `tools/paragraph.py` does this for paragraphs.

## 14. Ideas not done yet

1. **Fewer flow steps**: the only large speed lever left (16 -> 10 steps measured ~27%
   faster). Needs a word-error check first, for example Whisper large-v3 (beam 5, lowercase,
   strip punctuation, `jiwer`) plus UTMOS (`utmos22_strong`), the method F5-TTS uses.
2. Port the PR #5 vocoder kernel, especially for 4 takes.
3. Swap our chunked vocoder for the simpler PR #6 version (same speed, less memory).
4. Better flow schedules for 8-10 steps; selective guidance; flow layer caching. All change
   output, so they need the word-error check too.
5. Make `cosine130_185` the default after listening tests.
