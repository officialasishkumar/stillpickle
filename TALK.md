# Talk: PyTorch Conference Europe 2027

## Title

Still Pickle: One in Seven Popular PyTorch Models Ships No Safetensors, and 95% of Them Could

## Description

Safetensors is the default for new PyTorch models, and since PyTorch 2.6 torch.load refuses anything but tensors unless told otherwise. So what is left? We took the 30,000 most-downloaded models on the Hugging Face Hub (December 2026) and classified their weight files. Of the 13,542 with PyTorch weights, 14% (1,937 models, 253 million downloads a month) ship only pickle; the share falls from 57% of repositories created up to 2022 to 4% of those created in 2026. We then read the first bytes of each pickle-only checkpoint and listed the globals it imports, without unpickling anything. 95% import only tensors and containers: weights_only=True accepts them and a mechanical conversion would give them safetensors. The other 5% pickle whole Python objects (Ultralytics YOLO, flair, pyannote, OmegaConf configs) and cannot load under the default at all. 248 safetensors-only repositories still carry training_args.bin or optimizer pickles. The talk covers the method, its validation against torch.load, the families that hold out and why, and stillpickle, an open source checker.

## Benefits to the ecosystem

A measured map of what still blocks a pickle-free Hub, by library, with a checker anyone can run.

## Additional resources

https://github.com/officialasishkumar/stillpickle (code, tests and results; public before the event)
