"""List, rename or remove Caramel-2 voices.

    python tools/voice/manage_voices.py list
    python tools/voice/manage_voices.py rename OLD NEW
    python tools/voice/manage_voices.py remove NAME

A custom voice is weights/voice-<name>.safetensors and its tensors are named <name>.bk,
<name>.bv, <name>.rk, <name>.rv and <name>.vec, so a rename rewrites both the file name and
the tensor names. The two built-in voices live together in voices.safetensors and cannot be
renamed or removed here.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mlx.core as mx  # noqa: E402
import caramel as C  # noqa: E402

NAME_RE = re.compile(r"[A-Za-z0-9_-]+")


def voice_file(weights: Path, name: str) -> Path:
    return weights / f"voice-{name}.safetensors"


def cmd_list(weights: Path) -> None:
    for name in C.list_voices(weights):
        if name in C.BUILTIN_VOICES:
            print(f"{name:24s} built-in")
            continue
        f = voice_file(weights, name)
        d = mx.load(str(f))
        positions = d[f"{name}.bk"].shape[3] if f"{name}.bk" in d else "?"
        print(f"{name:24s} {positions} prefix positions  {f.stat().st_size / 1e6:.1f} MB  {f.name}")


def cmd_rename(weights: Path, old: str, new: str) -> None:
    if old in C.BUILTIN_VOICES or new in C.BUILTIN_VOICES:
        raise SystemExit("built-in voices cannot be renamed")
    if not NAME_RE.fullmatch(new):
        raise SystemExit("new name must use letters, digits, - or _")
    src, dst = voice_file(weights, old), voice_file(weights, new)
    if not src.exists():
        raise SystemExit(f"{src} not found")
    if dst.exists():
        raise SystemExit(f"{dst} already exists; remove it first")
    d = mx.load(str(src))
    mx.save_safetensors(str(dst), {new + "." + k.split(".", 1)[1]: v for k, v in d.items()})
    src.unlink()
    print(f"renamed {old} -> {new}")


def cmd_remove(weights: Path, name: str) -> None:
    if name in C.BUILTIN_VOICES:
        raise SystemExit("built-in voices cannot be removed")
    f = voice_file(weights, name)
    if not f.exists():
        raise SystemExit(f"{f} not found")
    f.unlink()
    print(f"removed {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(C.WEIGHTS), help="weights folder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("rename"); r.add_argument("old"); r.add_argument("new")
    d = sub.add_parser("remove"); d.add_argument("name")
    args = ap.parse_args()
    weights = Path(args.weights)
    if args.cmd == "list":
        cmd_list(weights)
    elif args.cmd == "rename":
        cmd_rename(weights, args.old, args.new)
    else:
        cmd_remove(weights, args.name)


if __name__ == "__main__":
    main()
