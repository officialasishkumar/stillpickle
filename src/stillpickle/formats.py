"""Classify a model repository by the weight files it ships."""
from __future__ import annotations

import re

SAFETENSORS = re.compile(r"\.safetensors$")
# files that torch.load() reads
PICKLE = re.compile(r"(\.pt|\.pth|\.ckpt|\.pkl|(^|/)pytorch_model[\w.\-]*\.bin|(^|/)diffusion_pytorch_model[\w.\-]*\.bin|(^|/)adapter_model\.bin|(^|/)model\.bin|(^|/)pytorch_lora_weights\.bin)$")
SIDE = re.compile(r"(^|/)(training_args\.bin|optimizer\.pt|scheduler\.pt|rng_state[\w.\-]*\.pth|scaler\.pt|trainer_state\.pt)$")
OTHER = {"gguf": re.compile(r"\.gguf$"), "onnx": re.compile(r"\.onnx$"), "tf": re.compile(r"(\.h5|\.tflite|saved_model\.pb)$"),
         "flax": re.compile(r"\.msgpack$"), "mlx": re.compile(r"\.npz$"), "ggml": re.compile(r"ggml.*\.bin$")}
PRIORITY = [re.compile(p) for p in (r"(^|/)pytorch_model\.bin$", r"(^|/)pytorch_model[\w.\-]*\.bin$", r"(^|/)adapter_model\.bin$",
                                     r"(^|/)diffusion_pytorch_model[\w.\-]*\.bin$", r"(^|/)model\.bin$", r"\.ckpt$", r"\.pth$", r"\.pt$", r"\.pkl$")]


def classify(files: list[str]) -> dict:
    st = [f for f in files if SAFETENSORS.search(f)]
    side = [f for f in files if SIDE.search(f)]
    pk = [f for f in files if PICKLE.search(f) and not SIDE.search(f) and not OTHER["ggml"].search(f)]
    other = sorted(k for k, rx in OTHER.items() if any(rx.search(f) for f in files))
    if st and pk:
        kind = "both"
    elif st:
        kind = "safetensors-only"
    elif pk:
        kind = "pickle-only"
    elif other:
        kind = "other-format"
    else:
        kind = "no-weights"
    primary = None
    for rx in PRIORITY:
        hit = sorted(f for f in pk if rx.search(f))
        if hit:
            primary = hit[0]
            break
    return {"kind": kind, "n_safetensors": len(st), "n_pickle": len(pk), "side_pickles": len(side),
            "other": other, "primary_pickle": primary}
