"""Export the fine-tuned ResNet18 to ONNX for the browser demo (docs/), then check ONNX == PyTorch."""
import glob

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from model import charger_resnet
from transforms import val_transform  # Resize 224 + ImageNet mean/std, same as evaluation

CLASSES = ["Benign", "Malignant"]
ONNX_PATH = "docs/model.onnx"

model = charger_resnet(num_classes=2, pretrained=False, freeze=False)
model.load_state_dict(torch.load("melanoma_resnet18.pth", map_location="cpu"))
model.eval()

torch.onnx.export(
    model, torch.zeros(1, 3, 224, 224), ONNX_PATH,
    input_names=["image"], output_names=["logits"], opset_version=17,
    external_data=False,  # single file: GitHub Pages serves it as is
)

# Self-check: ONNX Runtime must give the same logits as PyTorch on the demo samples
session = ort.InferenceSession(ONNX_PATH)
for path in sorted(glob.glob("docs/samples/*.jpg")):
    x = val_transform(Image.open(path).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        ref = model(x).numpy()
    out = session.run(None, {"image": x.numpy()})[0]
    assert np.allclose(ref, out, atol=1e-4), f"ONNX mismatch on {path}"
    p = torch.softmax(torch.from_numpy(out), 1)[0]
    print(f"{path}: {CLASSES[p.argmax()]} ({p.max():.1%})")
print(f"OK: {ONNX_PATH} matches PyTorch")
