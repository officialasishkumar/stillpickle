import io
import pickle
import zipfile
from collections import OrderedDict

from stillpickle.formats import classify
from stillpickle.scan import globals_in


def test_classify():
    assert classify(["config.json", "model.safetensors"])["kind"] == "safetensors-only"
    assert classify(["pytorch_model.bin", "model.safetensors"])["kind"] == "both"
    c = classify(["pytorch_model.bin", "training_args.bin"])
    assert c["kind"] == "pickle-only" and c["primary_pickle"] == "pytorch_model.bin" and c["side_pickles"] == 1
    assert classify(["training_args.bin", "model.safetensors"])["kind"] == "safetensors-only"
    assert classify(["x.gguf"])["kind"] == "other-format"
    assert classify(["README.md"])["kind"] == "no-weights"
    assert classify(["weights/best.pt"])["primary_pickle"] == "weights/best.pt"
    assert classify(["ggml-model-q4.bin"])["kind"] == "other-format"


def test_scan_zip_and_legacy():
    payload = pickle.dumps(OrderedDict(a=1), protocol=2)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("archive/data.pkl", payload)
        z.writestr("archive/data/0", b"\x00" * 64)
    r = globals_in(buf.getvalue())
    assert r["format"] == "zip" and r["complete"] and r["globals"] == ["collections OrderedDict"]
    r = globals_in(payload + b"\x00\x01\x02")
    assert r["format"] == "legacy" and "collections OrderedDict" in r["globals"]


def test_scan_truncated_zip():
    payload = pickle.dumps(OrderedDict((str(i), i) for i in range(500)), protocol=2)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("archive/data.pkl", payload)
    assert globals_in(buf.getvalue()[:200])["complete"] is False


def test_stack_global():
    r = globals_in(pickle.dumps(OrderedDict(a=1), protocol=4))
    assert "collections OrderedDict" in r["globals"]
