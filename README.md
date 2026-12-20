# stillpickle

Which popular PyTorch checkpoints are still pickle, and what do they import?
A census of the 30,000 most-downloaded Hugging Face models (20 Dec 2026) and a checker.

```
$ stillpickle check facebook/contriever Ultralytics/YOLOv8
facebook/contriever: pickle-only (0 safetensors, 1 pickle weight files, 0 side pickles)
  pytorch_model.bin: zip container, 4 imports read from the first 512 kB
  only tensors and containers: loads with weights_only=True (torch 2.12.0) and can be saved as safetensors
Ultralytics/YOLOv8: pickle-only (0 safetensors, 5 pickle weight files, 0 side pickles)
  yolov8l.pt: zip container, 23 imports read from the first 512 kB
  torch.load(weights_only=True) refuses it (torch 2.12.0); it needs:
    torch.nn.modules.activation.SiLU
    ...
```

The checker reads the file list and the first bytes of the checkpoint over HTTP and decodes pickle
opcodes with `pickletools`. It never unpickles and needs no dependencies; if PyTorch is installed it
uses that version's `weights_only` allow-list, otherwise the list saved in `results/`.

Headline numbers ([results/RESULTS.md](results/RESULTS.md)): 14.3% of popular models with PyTorch
weights ship only pickle (253 M downloads a month); 95% of those hold only tensors and would load
with `weights_only=True`; 4.7% pickle whole Python objects and are refused.

Reproduce: `PYTHONPATH=src python3 -m stillpickle.collect 30000` then
`PYTHONPATH=src python3 -m stillpickle.analyze` (about 15 minutes, anonymous Hub access).

MIT licence.
