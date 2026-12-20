"""stillpickle check MODEL: weight formats of a Hub model and what its pickle checkpoint imports."""
from __future__ import annotations

import argparse
import glob
import json
import sys
import urllib.request
from pathlib import Path

from . import hub
from .analyze import norm
from .formats import classify
from .scan import globals_in


def allowed_globals() -> tuple[set[str], str]:
    try:  # the list of the installed PyTorch, when there is one
        import torch
        from torch import _weights_only_unpickler as w
        return set(w._get_allowed_globals()), "torch " + torch.__version__
    except Exception:
        here = Path(__file__).resolve().parents[2] / "results"
        f = sorted(glob.glob(str(here / "allowed_globals_torch_*.json")))[-1]
        return set(json.loads(Path(f).read_text())), Path(f).stem.replace("allowed_globals_", "").replace("_", " ")


def check(model: str) -> int:
    info = json.load(hub.get(f"{hub.API}/api/models/{model}"))
    files = [s["rfilename"] for s in info.get("siblings") or []]
    c = classify(files)
    print(f"{model}: {c['kind']} ({c['n_safetensors']} safetensors, {c['n_pickle']} pickle weight files, {c['side_pickles']} side pickles)")
    if not c["primary_pickle"]:
        return 0
    for size in (1 << 19, 1 << 22, 1 << 24):
        r = globals_in(hub.head_bytes(model, c["primary_pickle"], size))
        if r["complete"] or r["format"] != "zip":
            break
    allowed, src = allowed_globals()
    extra = sorted(g for g in map(norm, r["globals"]) if g not in allowed)
    print(f"  {c['primary_pickle']}: {r['format']} container, {len(r['globals'])} imports read from the first {size >> 10} kB")
    if r["format"] == "unknown":
        print("  not a PyTorch pickle")
        return 0
    if extra:
        print(f"  torch.load(weights_only=True) refuses it ({src}); it needs:")
        for g in extra[:12]:
            print("    " + g)
        if len(extra) > 12:
            print(f"    ... and {len(extra) - 12} more")
        return 2
    print(f"  only tensors and containers: loads with weights_only=True ({src}) and can be saved as safetensors")
    return 1 if c["kind"] == "pickle-only" else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stillpickle")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("models", nargs="+")
    args = ap.parse_args(argv)
    return max(check(m) for m in args.models)


if __name__ == "__main__":
    sys.exit(main())
