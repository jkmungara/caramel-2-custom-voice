"""Interleaved A/B timing of two caramel.py checkouts, each trial in a fresh process.

    python tools/bench/ab.py /path/to/old/checkout /path/to/new/checkout --trials 3

Absolute timings drift when a Mac warms up and throttles, so comparing runs from different
times is unreliable. This runs A, B, A, B, ... and reports the median per case plus the
per-trial change, which is what decisions in docs/performance.md are based on.
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
CODE = r'''
import sys, time, json, statistics
sys.path.insert(0, sys.argv[1])
from pathlib import Path
import caramel as C
e = C.CaramelEngine(Path(sys.argv[3]))
T = {"short": "Hey, um... I'm Caramel. This is me.",
     "long": "Honestly, I think the best part of the whole trip was the small town we stumbled into by accident, because everyone there was so kind, and the food was amazing, and we just sat and talked for hours."}
out = {}
for bo in (1, 4):
    for k, t in T.items():
        rs = []
        for r in range(4):
            _, _, el = e.generate(t, best_of=bo, output=Path(f"/tmp/caramel_ab_{sys.argv[2]}.wav"))
            if r: rs.append(el)
        out[f"{k}_bo{bo}"] = statistics.median(rs)
rs = []
for r in range(4):
    t0 = time.perf_counter(); [c for c in e.stream(T["long"])]; el = time.perf_counter() - t0
    if r: rs.append(el)
out["stream_long"] = statistics.median(rs)
print(json.dumps(out))
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--weights", default=str(WEIGHTS))
    args = ap.parse_args()
    res = {"A": [], "B": []}
    for _ in range(args.trials):
        for lab, src in (("A", args.a), ("B", args.b)):
            o = subprocess.check_output([sys.executable, "-c", CODE, src, lab, args.weights], stderr=subprocess.DEVNULL)
            res[lab].append(json.loads(o.decode().strip().splitlines()[-1]))
    for k in res["A"][0]:
        a = [r[k] for r in res["A"]]; b = [r[k] for r in res["B"]]
        d = [round((y - x) / x * 100, 1) for x, y in zip(a, b)]
        print(f"{k:14s} A {statistics.median(a):.3f}s  B {statistics.median(b):.3f}s  per-trial change {d} %")


if __name__ == "__main__":
    main()
