# CXR research prototype — developer handover
Not a clinical diagnostic device. Do not use for treatment decisions. No frontend, backend or network service is included.

## Run
Use Python compatible with the recorded dependencies; install the matching PyTorch/torchvision CPU or CUDA wheels for your platform. From this directory:

```python
from pipeline import CXREngine
engine = CXREngine(device='cpu')
result = engine.analyze('authorized_deidentified_photo.jpg')
second = engine.analyze('second_photo.jpg', attempt=1)
comparison = engine.compare(result, second)
```

For already prepared input use `analyze_preprocessed(a)` with a uint8 384x384 grayscale array BEFORE model percentile clipping. `heatmap_labels=('Effusion',)` enables approximate Grad-CAM++ (model attention, not a confirmed lesion). `corners` is four xy points in EXIF-oriented coordinates. Confirm same-film identity yourself before comparison. `attempt` starts at zero; after two recapture attempts unresolved quality problems defer. The caller must maintain session attempt counts. Scores for deferred labels are research probabilities, not categorical findings. Quality failures return no predictions by default. `experimental_override=True` is only for controlled research, not normal use. An uncertainty flag does not automatically request recapture.

## Model contract
B6 compact: DenseNet F1, EfficientNet F3, DenseNet B50. Class-specific weighted logits then frozen B6 sigmoid calibration. Seven labels in config/model.json. RGB quality evaluation precedes grayscale conversion; percentile clipping and filtering belong only to runtime.py. No training or downloads at inference. Checkpoint hashes validated at startup. Only load the supplied trusted weights. Verify dataset/model redistribution permissions before sharing outside the project.

## Evidence and limits
Historical NIH test macro AUROC 0.80832; B7 natural CheXphoto five-label AUROC 0.67070. Regional recovery did not establish superiority to global recovery. M2 uses provisional quality thresholds and independent entropy deferral, not the disabled B75 policy. Quality calibration uses synthetic images; no native camera validation, no clinical validation. The reused cohorts were inspected previously. Original NIH checkpoint training membership is independently unverified. A quality pass, low entropy, or heatmap is not evidence of diagnostic correctness. Real paired captures and external validation remain outstanding. No identifiers or raw images are stored by this engine.
