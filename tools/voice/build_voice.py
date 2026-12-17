"""Turn reference latents into a Caramel-2 voice file: weights/voice-<name>.safetensors.

A voice is the attention cache of a reference prefix, the same layout as VoxCPM2's
reference-only mode:

    [token 103]  reference-audio patches  [token 104]

Text positions use the token embedding; audio positions use the patch encoder. The base LM
output is FSQ-quantized at audio positions, and the residual LM sees the base output fused
with the audio embedding. The built-in voices start with token 103 at position 0 the same way
(checked: their position-0 keys match to bf16 rounding).

Run with the Caramel-2 environment (MLX):

    python tools/voice/build_voice.py myvoice speaker.npy
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mlx.core as mx  # noqa: E402
import caramel as C  # noqa: E402

REF_START, REF_END = 103, 104


def build(engine: C.CaramelEngine, name: str, lat: np.ndarray) -> dict:
    m = engine.model
    n = lat.shape[0]
    tokens = mx.array(np.array([[REF_START] + [0] * n + [REF_END]], dtype=np.int32))
    text_mask = mx.array(np.array([1] + [0] * n + [1], dtype=np.float32))[None, :, None].astype(mx.bfloat16)
    audio_mask = 1 - text_mask
    zero = np.zeros((1, 4, lat.shape[2]), dtype=np.float32)
    feats = mx.array(np.concatenate([zero, lat.astype(np.float32), zero])[None]).astype(mx.bfloat16)

    feat_emb = m.enc_to_lm_proj(m.feat_encoder(feats))
    enc, base_kv = m.base_lm(text_mask * m.base_lm.embed_tokens(tokens) + audio_mask * feat_emb, causal=True)
    enc_q = m.fsq_layer(enc) * audio_mask + enc * text_mask
    _, res_kv = m.residual_lm(m.fusion_concat_proj(mx.concatenate([enc_q, audio_mask * feat_emb], axis=-1)), causal=True)

    flat = lat.reshape(-1, lat.shape[-1])
    norms = np.linalg.norm(flat, axis=1)
    vec = flat[norms >= np.percentile(norms, 25)].mean(axis=0).astype(np.float32)
    return {f"{name}.bk": mx.stack([k for k, _ in base_kv]), f"{name}.bv": mx.stack([v for _, v in base_kv]),
            f"{name}.rk": mx.stack([k for k, _ in res_kv]), f"{name}.rv": mx.stack([v for _, v in res_kv]),
            f"{name}.vec": mx.array(vec)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="voice name, used as --voice <name> (letters, digits, - and _)")
    ap.add_argument("latents", help=".npy from encode_reference.py")
    ap.add_argument("--weights", default=str(C.WEIGHTS), help="weights folder (default: the Caramel-2 one)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing voice file")
    args = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name) or args.name in C.BUILTIN_VOICES:
        raise SystemExit("name must use letters, digits, - or _, and not be a built-in voice")
    weights = Path(args.weights)
    out = weights / f"voice-{args.name}.safetensors"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; pass --force to replace it")

    lat = np.load(args.latents)
    if lat.ndim != 3 or lat.shape[1:] != (4, 64):
        raise SystemExit(f"expected latents of shape (patches, 4, 64), got {lat.shape}")

    engine = C.CaramelEngine(weights)
    voice = build(engine, args.name, lat)
    mx.save_safetensors(str(out), voice)
    print(f"saved {out} ({lat.shape[0] + 2} prefix positions)")
    vec = np.array(voice[f"{args.name}.vec"])
    for other, v in engine.voices.items():
        if other != args.name:
            s = float(vec @ v["vec"] / (np.linalg.norm(vec) * np.linalg.norm(v["vec"]) + 1e-8))
            print(f"  timbre similarity to {other}: {s:.3f}")


if __name__ == "__main__":
    main()
