"""Census numbers: weight formats of the most-downloaded models, and what the pickle-only ones import."""
from __future__ import annotations

import collections
import json
from pathlib import Path

DANGEROUS = {"os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "runpy", "importlib", "pty", "webbrowser", "ctypes"}
DANGEROUS_BUILTINS = {"eval", "exec", "compile", "__import__", "breakpoint"}
PY2 = {"__builtin__": "builtins", "copy_reg": "copyreg"}


def norm(g: str) -> str:
    mod, _, name = g.partition(" ")
    return f"{PY2.get(mod, mod)}.{name}"


def family(g: str) -> str:
    mod = g.split(".")[0]
    if mod in ("torch",):
        parts = g.split(".")
        return "torch.nn (pickled modules)" if len(parts) > 1 and parts[1] == "nn" else "torch (other)"
    return {"pytorch_lightning": "lightning", "lightning": "lightning", "lightning_fabric": "lightning",
            "numpy": "numpy", "_codecs": "codecs", "__main__": "__main__ (author's script)"}.get(mod, mod)


def run(raw: Path, allowed_path: Path) -> dict:
    allowed = set(json.loads(allowed_path.read_text()))
    models = [json.loads(line) for line in (raw / "models.jsonl").open()]
    scans = {r["id"]: r for r in map(json.loads, (raw / "scan.jsonl").open())}
    total_dl = sum(m["downloads"] for m in models)
    kinds = collections.Counter(m["kind"] for m in models)
    dl = collections.Counter()
    for m in models:
        dl[m["kind"]] += m["downloads"]
    torch_like = [m for m in models if m["kind"] in ("both", "safetensors-only", "pickle-only")]
    by_year = collections.defaultdict(collections.Counter)
    for m in torch_like:
        by_year[m["created"][:4]][m["kind"]] += 1
    side = sum(1 for m in models if m["side_pickles"])
    side_st = sum(1 for m in models if m["side_pickles"] and m["kind"] == "safetensors-only")

    po = [m for m in models if m["kind"] == "pickle-only"]
    verdict = collections.Counter()
    vdl = collections.Counter()
    fam = collections.Counter()
    fam_dl = collections.Counter()
    glob = collections.Counter()
    fmt = collections.Counter()
    examples = collections.defaultdict(list)
    by_ext = collections.Counter()
    for m in po:
        s = scans.get(m["id"])
        ext = m["primary_pickle"].rsplit(".", 1)[-1]
        if s is None:
            v = "gated-or-not-scanned"
        elif s.get("error"):
            v = "fetch-error"
        elif s["format"] == "unknown":
            v = "not-a-torch-pickle"
        elif not s["complete"] and not s["globals"]:
            v = "unreadable-head"
        else:
            fmt[s["format"]] += 1
            g = {norm(x) for x in s["globals"]}
            extra = sorted(x for x in g if x not in allowed)
            danger = [x for x in extra if x.split(".")[0] in DANGEROUS or (x.startswith("builtins.") and x.split(".")[1] in DANGEROUS_BUILTINS)]
            if danger:
                v = "imports-code-execution-primitives"
            elif extra:
                v = "refused-by-weights-only"
            else:
                v = "loads-with-weights-only" if s["complete"] else "allowed-so-far-head-truncated"
            if extra:
                fams = {family(x) for x in extra}
                for f in fams:
                    fam[f] += 1
                    fam_dl[f] += m["downloads"]
                    if len(examples[f]) < 3:
                        examples[f].append(m["id"])
                for x in extra:
                    glob[x] += 1
        verdict[v] += 1
        vdl[v] += m["downloads"]
        by_ext[(ext, v)] += 1
    scanned = sum(n for v, n in verdict.items() if v in ("loads-with-weights-only", "refused-by-weights-only", "imports-code-execution-primitives", "allowed-so-far-head-truncated"))
    return {
        "snapshot": "2026-12-20", "models": len(models), "downloads_30d": total_dl,
        "min_downloads": models[-1]["downloads"],
        "kinds": dict(kinds), "kind_downloads": dict(dl),
        "torch_like": len(torch_like),
        "by_year": {y: dict(c) for y, c in sorted(by_year.items())},
        "side_pickles": {"models": side, "in_safetensors_only": side_st},
        "pickle_only": {"models": len(po), "downloads": sum(m["downloads"] for m in po), "scanned": scanned,
                        "verdict": dict(verdict), "verdict_downloads": dict(vdl), "container": dict(fmt),
                        "extra_global_families": fam.most_common(25),
                        "family_downloads": {k: fam_dl[k] for k, _ in fam.most_common(25)},
                        "family_examples": {k: examples[k] for k, _ in fam.most_common(12)},
                        "top_extra_globals": glob.most_common(25),
                        "by_extension": {f"{e}:{v}": n for (e, v), n in sorted(by_ext.items())},
                        "libraries": collections.Counter(m["library"] or "none" for m in po).most_common(12)},
    }


if __name__ == "__main__":
    import glob as _g
    allowed = sorted(_g.glob("results/allowed_globals_torch_*.json"))[-1]
    out = run(Path("results/raw"), Path(allowed))
    Path("results/summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:6000])
