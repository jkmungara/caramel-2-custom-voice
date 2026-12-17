# Performance notes

Measured on an Apple M5 Pro (64 GB), MLX 0.32.5, 16 flow steps unless stated. The machine
throttled during testing, so every decision below uses **interleaved A/B runs in fresh
processes**, not absolute numbers from separate sessions. Upstream output is bitwise
reproducible run to run, which made exact output comparisons possible.

## Where the time goes

Each 160 ms patch of audio costs about 42 ms:

- flow decoder: 15 evaluations x about 2.3 ms = about 34.5 ms (12 layers, batch 2 for guidance, 11 tokens)
- autoregressive step: about 7 ms (14 + 4 LM layers, 12-layer patch encoder)

The flow step is GPU-bound on kernel count and weight reads, not on Python launch overhead.
Cutting flow steps is the only large lever left; it changes output and needs a quality check
(word error rate, naturalness) before it can be a default.

## Kept

| change | output | speed |
| --- | --- | --- |
| vocode file output in chunks during generation | before mastering, max diff 1.5e-4 vs one-shot (stream() already shows 9e-5) | `--best-of 1` -6..-7%, four takes -11..-14%, peak memory 5.46 -> 3.06 GB |
| RoPE as one Metal kernel per tensor | bitwise identical | flow step 2.73 -> 2.52 ms, AR step 8.55 -> 8.24 ms |

The mastering step's Opus round trip turns any tiny change (even 1e-5 noise) into about
25 dB SNR difference in the final file, so mastered files are compared before mastering.

## Tried and rejected

| idea | result |
| --- | --- |
| warm-up at engine load | no measurable gain: first request 1.46 s vs 1.50 s. The one 7 s cold start seen was the first-ever Metal shader compile, which macOS caches |
| `mx.fast.rope` | about 5% faster flow step, but angles are computed in a different order, so about 2e-5 of elements differ by one bf16 ulp and the autoregressive loop turns that into a different take |
| `mx.slice_update` for the KV cache | no difference from `mx.where` (7.19/7.21 ms vs 7.30/6.99 ms) |
| compile the whole 15-step flow loop as one graph | slower: 38 ms vs 34.5 ms per patch |
| batch the vocoder over the four takes | same output, slower (0.82 s vs 0.59 s): the vocoder is compute-bound and padding adds work |
| fp16/bf16 vocoder | no speed gain |
| 8-bit / 4-bit quantization | 10% / 25% faster but changes output; not used |
| attend only to valid cache entries | estimated at most 3% for default lengths; not implemented |

## Voice quality observations

A multi-seed sweep (24 single takes per setting) found the built-in `--schedule cosine130_185`
gave the highest harmonic-to-noise ratio and the fewest rough takes, at the same speed:

| setting | HNR mean | worst 10% HNR |
| --- | ---: | ---: |
| default `cosine125_180` | 0.650 | 0.493 |
| `cosine130_185` | 0.679 | 0.574 |
| 32 steps | 0.661 | 0.544 |

This is a proxy metric, not a listening test, so the default is unchanged. Try
`--schedule cosine130_185` if a voice sounds rough.
