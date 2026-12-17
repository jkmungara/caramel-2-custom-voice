"""Latency and output-equivalence benchmark for one copy of caramel.py.

    python tools/bench/latency.py mylabel                       # measure this checkout
    python tools/bench/latency.py base --save-ref base          # also save reference outputs
    python tools/bench/latency.py new  --cmp-ref base           # compare outputs to a reference
    python tools/bench/latency.py old --src /path/to/other/checkout

Measures load time, the first (cold) request, median and p95 over --runs warm runs for
short and long text with best_of 1 and 4, streaming time to first audio and total, the
stream-vs-one-shot vocoder difference, and peak MLX memory. Reference outputs are mastered
WAVs and stream chunks; comparison reports max |diff| and whether they are bitwise equal.
Results go to tools/bench/results/<label>.json.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("label")
ap.add_argument("--src", default=str(HERE.parents[1]), help="folder with the caramel.py to measure")
ap.add_argument("--weights", default=str(HERE.parents[1] / "weights"))
ap.add_argument("--save-ref"); ap.add_argument("--cmp-ref")
ap.add_argument("--runs", type=int, default=8)
a = ap.parse_args()

t_proc = time.perf_counter()
sys.path.insert(0, a.src)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import mlx.core as mx  # noqa: E402
import caramel as C  # noqa: E402

TEXTS = {
    "short": "Hey, um... I'm Caramel. This is me.",
    "long": ("Honestly, I think the best part of the whole trip was the small town we stumbled into by accident, "
             "because everyone there was so kind, and the food was amazing, and we just sat and talked for hours."),
}
REFS = HERE / "refs"; RESULTS = HERE / "results"; TMP = HERE / "tmp"
for d in (REFS, RESULTS, TMP):
    d.mkdir(exist_ok=True)


def summ(xs):
    return {"median": round(statistics.median(xs), 4), "p95": round(float(np.percentile(xs, 95)), 4)}


t = time.perf_counter(); eng = C.CaramelEngine(Path(a.weights)); load = time.perf_counter() - t
res = {"label": a.label, "src": a.src, "import_s": round(t - t_proc, 3), "load_s": round(load, 3), "cold": {}}
outs = {}
for bo in (1, 4):
    for k, txt in TEXTS.items():
        ts = []
        for r in range(a.runs + 1):
            p, dur, el = eng.generate(txt, output=TMP / f"{a.label}_{k}_bo{bo}.wav", best_of=bo)
            if r == 0:
                res["cold"][f"{k}_bo{bo}"] = round(el, 3)
                res.setdefault("first_request_s", round(el, 3))
                outs[f"gen_{k}_bo{bo}"] = sf.read(str(p), dtype="float32")[0]
            else:
                ts.append(el)
        res[f"gen_{k}_bo{bo}"] = {"audio_s": round(dur, 3), **summ(ts), "rtf_median": round(statistics.median(ts) / dur, 4)}
for k, txt in TEXTS.items():
    ttfa, tot = [], []
    for r in range(a.runs + 1):
        t0 = time.perf_counter(); first = None; chunks = []
        for ch in eng.stream(txt, C.VOICES[0]):
            if first is None:
                first = time.perf_counter() - t0
            chunks.append(ch)
        el = time.perf_counter() - t0
        if r == 0:
            outs[f"stream_{k}"] = np.concatenate(chunks)
        else:
            ttfa.append(first); tot.append(el)
    n = len(outs[f"stream_{k}"]) / C.SAMPLE_RATE
    res[f"stream_{k}"] = {"audio_s": round(n, 3), "ttfa": summ(ttfa), "total": summ(tot),
                          "rtf_median": round(statistics.median(tot) / n, 4)}
for k, txt in TEXTS.items():
    lat = mx.concatenate(list(eng._patches(txt, C.VOICES[0], 697, 7, "normal", "cosine125_180")), axis=1)
    full = eng.vocoder.decode(lat); s = outs[f"stream_{k}"]
    res[f"stream_vs_full_{k}"] = {"len_stream": len(s), "len_full": len(full),
                                  "max_abs_diff": float(np.abs(s - full).max()) if len(s) == len(full) else None}
res["peak_mem_gb"] = round(mx.get_peak_memory() / 1e9, 3)
if a.save_ref:
    np.savez(REFS / f"{a.save_ref}.npz", **outs)
if a.cmp_ref:
    ref = np.load(REFS / f"{a.cmp_ref}.npz")
    res["vs_ref_" + a.cmp_ref] = {
        k: {"len_ref": len(ref[k]), "len": len(outs[k]),
            "max_abs_diff": float(np.abs(ref[k] - outs[k]).max()) if len(ref[k]) == len(outs[k]) else None,
            "bitwise_equal": bool(len(ref[k]) == len(outs[k]) and np.array_equal(ref[k], outs[k]))}
        for k in ref.files}
print(json.dumps(res, indent=1))
(RESULTS / f"{a.label}.json").write_text(json.dumps(res, indent=1))
