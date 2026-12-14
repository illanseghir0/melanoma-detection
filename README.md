# Melanoma detection with CNNs (PyTorch)

**[▶ Live demo](https://illanseghir0.github.io/melanoma-detection/)**: runs in your browser, nothing to install.

Binary classification of dermoscopic images (benign vs malignant), going step by step from a small CNN trained from scratch to a fine-tuned ResNet18.
The final model reaches **95.8% accuracy** on 2,000 test images.

Course project, ENSEIRB-MATMECA, Telecommunications engineering, 2nd year (2025-2026).

[![Demo screenshot](figures/demo.png)](https://illanseghir0.github.io/melanoma-detection/)

## Results

Final model: ResNet18 pre-trained on ImageNet, with `layer4` and the classifier fine-tuned (differential learning rates: 1e-4 for `layer4`, 1e-3 for the classifier).

| | Predicted benign | Predicted malignant |
|---|---:|---:|
| **Benign** (1,000) | 973 | 27 |
| **Malignant** (1,000) | 57 | 943 |

Accuracy 95.8% · malignant recall 94.3% · malignant precision 97.2%.

### What each step brought

Every model is trained for 20 epochs, batch size 32, and evaluated on the same 2,000 images.

| Step | Change | Accuracy | Trainable params |
|---|---|---:|---:|
| P5 | Small CNN from scratch (3 conv blocks + dense head) | 91.2% | 12.9 M |
| P6 | + per-channel normalization (mean/std computed on the train set) | 94.2% | 12.9 M |
| P7 | + data augmentation (flips, rotation, color jitter) | 92.8% | 12.9 M |
| P8 | Optimizer comparison: Adam 1e-3 / Adam 1e-4 / SGD + momentum | 94.5% / 93.3% / 93.9% | 12.9 M |
| P9 | Adam 1e-3 + StepLR scheduler | 94.6% | 12.9 M |
| P11 | ResNet18, frozen backbone (classifier only) | 90.4% | 1,026 |
| P12 | ResNet18, `layer4` fine-tuned | **95.8%** | 8.4 M |

Takeaways:
- **Normalization** gave the largest gain on the from-scratch CNN (+3 points) and faster convergence.
- **Augmentation** did not raise accuracy, but it stopped the validation loss from climbing (overfitting).
- **The scheduler** kept the validation loss stable (0.206 vs 0.311 at epoch 20) and halved the train/validation gap.
- **Frozen ImageNet features underperform the small CNN** (90.4%): object-level features from ImageNet do not transfer well to skin lesions. Unfreezing only `layer4` closes that gap and gives the best model.
- **The 57 false negatives matter more than the 27 false positives**: a missed melanoma is worse than a false alarm. The next step would be lowering the decision threshold on P(malignant) to trade precision for recall.

| Fine-tuning curves | Model errors (top: missed melanomas) |
|---|---|
| ![Fine-tuning curves](figures/partie12_resnet_finetune.png) | ![Error examples](figures/partie13_erreurs.png) |

All figures are in [`figures/`](figures/).

## Run it

```sh
git clone https://github.com/illanseghir0/melanoma-detection && cd melanoma-detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

1. Download the [Melanoma Cancer Dataset](https://www.kaggle.com/datasets/bhaveshmittal/melanoma-cancer-dataset) from Kaggle and unzip it so that you get `data/train/{Benign,Malignant}` and `data/test/{Benign,Malignant}`.
2. Download `melanoma_resnet18.pth` from the [latest release](https://github.com/illanseghir0/melanoma-detection/releases/latest) into the repository root.
3. `python main.py`: by default it evaluates the released model (confusion matrix + error examples in `figures/`). The `RUN_PARTIE_*` flags at the top of the file turn on each training step. Each one takes a few minutes on Apple Silicon (MPS), CUDA or CPU.

`python export_onnx.py` rebuilds the browser model (`docs/model.onnx`) and checks that ONNX Runtime gives the same output as PyTorch.

## Project structure

| File | Role |
|---|---|
| `main.py` | All experiments (P1 to P13), each behind a flag |
| `model.py` | Small CNN and ResNet18 loader |
| `dataset.py` | PyTorch `Dataset` for the image folders |
| `train.py` | Training and evaluation loops |
| `transforms.py` | Preprocessing and augmentation pipelines |
| `export_onnx.py` | Export to ONNX for the web demo, with a parity check |
| `docs/` | Static web demo (GitHub Pages, ONNX Runtime Web) |

Code comments are in French (school project).

## Limitations

- **Not a medical device.** Do not use it on a real skin lesion.
- The Kaggle test split was used as the validation set, including to pick the best fine-tuning epoch, so 95.8% is slightly optimistic. A clean evaluation would need a third, untouched split.
- All images come from one dataset. The model has not been tested on images from other clinics or devices, and phone photos are out of distribution.

## Credits

Dataset: [bhaveshmittal/melanoma-cancer-dataset](https://www.kaggle.com/datasets/bhaveshmittal/melanoma-cancer-dataset) on Kaggle. The 6 demo images come from its test split.
