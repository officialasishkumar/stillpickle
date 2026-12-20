"""Step 1: list the most-downloaded models and classify their weight formats.
Step 2: for pickle-only models, read the head of the primary checkpoint and list its imports."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import hub
from .formats import classify
from .scan import globals_in


def list_top(n: int, out: Path) -> int:
    with out.open("w") as f:
        k = 0
        for m in hub.list_models(n):
            files = [s["rfilename"] for s in m.get("siblings") or []]
            row = {"id": m["id"], "downloads": m.get("downloads", 0), "library": m.get("library_name"),
                   "pipeline": m.get("pipeline_tag"), "created": (m.get("createdAt") or "")[:10],
                   "modified": (m.get("lastModified") or "")[:10], "gated": m.get("gated"),
                   "n_files": len(files), **classify(files)}
            f.write(json.dumps(row) + "\n")
            k += 1
            if k % 5000 == 0:
                print("listed", k, file=sys.stderr, flush=True)
    return k


def scan_one(row: dict) -> dict:
    out = {"id": row["id"], "file": row["primary_pickle"]}
    try:
        for size in (1 << 19, 1 << 22, 1 << 24):
            r = globals_in(hub.head_bytes(row["id"], row["primary_pickle"], size))
            if r["complete"] or r["format"] != "zip":
                break
        out.update(r, head=size)
    except Exception as e:
        out.update(error=f"{type(e).__name__}: {str(e)[:80]}")
    return out


def scan(models: Path, out: Path, workers: int = 6) -> int:
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    rows = [r for r in map(json.loads, models.open())
            if r["kind"] == "pickle-only" and r["primary_pickle"] and r["id"] not in done and not r.get("gated")]
    with out.open("a") as f, ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(scan_one, rows), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            if i % 500 == 0:
                print("scanned", i, "of", len(rows), file=sys.stderr, flush=True)
    return len(rows)


if __name__ == "__main__":
    raw = Path("results/raw")
    raw.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    if not (raw / "models.jsonl").exists():
        print("listed", list_top(n, raw / "models.jsonl"), file=sys.stderr, flush=True)
    print("scanned", scan(raw / "models.jsonl", raw / "scan.jsonl"), file=sys.stderr, flush=True)
