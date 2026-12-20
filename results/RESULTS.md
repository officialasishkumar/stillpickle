# Results (snapshot 20 Dec 2026)

Source: the 30,000 most-downloaded models on the Hugging Face Hub (2,205 to 142 million downloads in
30 days; 2.98 billion in total), their file lists, and the first bytes of one checkpoint per
pickle-only model. Nothing was unpickled: imports are read with `pickletools`.

## Weight formats

| | models | downloads / 30 days |
|---|---:|---:|
| safetensors only | 9,406 | 1,120 M |
| safetensors and pickle | 2,199 | 741 M |
| pickle only (`.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`) | 1,937 | 253 M |
| other formats only (GGUF, ONNX, TF, CTranslate2 ...) | 15,744 | 699 M |
| no weight files | 714 | 169 M |

Of the 13,542 models with PyTorch weights, 14.3% are pickle-only (12.0% of their downloads).
68 files that look like pickle by name (`model.bin`) are another format (CTranslate2) and are counted
under "other".

Pickle-only share by the year the repository was created (models with PyTorch weights):
2022 and earlier 57%, 2023 27%, 2024 10%, 2025 10%, 2026 4%.

539 repositories ship side pickles (`training_args.bin`, `optimizer.pt`, `scheduler.pt`, RNG state);
248 of them are otherwise safetensors-only.

## What the pickle-only checkpoints import

1,878 of the 1,937 were read (54 are gated, 5 unreadable). Container: 1,616 zip (PyTorch 1.6+),
262 legacy.

| verdict against PyTorch 2.12's `weights_only` allow-list | models | share | downloads / 30 days |
|---|---:|---:|---:|
| only tensors and containers: loads with `weights_only=True` | 1,785 | 95.0% | 226 M |
| needs other globals: refused by `weights_only=True` | 89 | 4.7% | 15.9 M |
| allowed so far, pickle longer than the 16 MB read | 4 | 0.2% | - |

What the 89 need: `torch.nn` module classes (53 models, whole pickled modules), `ultralytics` (44),
`builtins.getattr` and similar (20), `numpy` (15), `flair` (12), `omegaconf`, `typing`, `collections`
(6 each), `pyannote` (3), `argparse` (2). The most downloaded: Bingsu/adetailer (7.0 M),
pyannote/wespeaker-voxceleb-resnet34-LM (4.6 M).

Validation: 12 small checkpoints (6 predicted to load, 6 predicted refused) were downloaded and
passed to `torch.load(..., weights_only=True)` on PyTorch 2.12.0; all 12 behaved as predicted
(`results/validation.json`).

Limits: one checkpoint per repository (by file-name priority), read from `main`; a repository is
judged by file names, not by which file a library actually loads; legacy-format files are read until
the first undecodable byte; the allow-list is that of one PyTorch version; downloads are the Hub's
30-day counter per repository, not per file.
