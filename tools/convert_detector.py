"""
Convert the team's deepfake model into a browser (ONNX) model for the GitHub Pages site,
then CHECK that the browser model gives the same scores as the team's Python detector.

    pip install torch transformers onnx onnxruntime "opencv-python-headless<5"
    python tools/convert_detector.py            (writes models/ next to index.html)
    python tools/convert_detector.py --upload your-hf-username/deep-fake-detector-v2-onnx
                                                (also uploads it to Hugging Face, for Netlify;
                                                 run "huggingface-cli login" first)

The GitHub Action runs this automatically. Output: models/deep-fake-detector-v2/
    config.json, preprocessor_config.json, detector.json (which file the page should load)
    onnx/model_quantized.onnx  (8-bit, ~87 MB)  - used if its scores match Python closely
    onnx/model.onnx            (full precision, ~343 MB) - used otherwise

It prints a table comparing, for every sample image in the repo:
    python  = team's Python model (full precision) on the team's Haar face crop
    onnx32  = browser model, full precision
    onnx8   = browser model, 8-bit
"""
import glob
import json
import os
import re
import sys

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detection_model"))
from preprocessing.face_crop import crop_face   # team's face crop (Haar, 20% margin, 224x224)

# Use exactly the model named in the team's detector (detection_model/detection/detector.py)
with open(os.path.join(ROOT, "detection_model", "detection", "detector.py")) as f:
    MODEL = re.search(r'^MODEL\s*=\s*["\']([^"\']+)["\']', f.read(), re.M).group(1)
print("Converting", MODEL)

MAX_DIFF = 0.03   # 8-bit model is used only if its fake scores are within 0.03 of Python
args = sys.argv[1:]
UPLOAD = args[args.index("--upload") + 1] if "--upload" in args else None
args = [a for i, a in enumerate(args) if a != "--upload" and (i == 0 or args[i - 1] != "--upload")]
SITE = args[0] if args else ROOT                    # folder that holds index.html
OUT = os.path.join(SITE, "models", "deep-fake-detector-v2")
os.makedirs(os.path.join(OUT, "onnx"), exist_ok=True)
fp32_path = os.path.join(OUT, "onnx", "model.onnx")
q8_path = os.path.join(OUT, "onnx", "model_quantized.onnx")

model = AutoModelForImageClassification.from_pretrained(MODEL).eval()
processor = AutoImageProcessor.from_pretrained(MODEL)
processor.save_pretrained(OUT)
model.config.save_pretrained(OUT)
labels = model.config.id2label
fake_idx = next(i for i, l in labels.items() if "fake" in l.lower())
print("Labels:", labels, "| fake label index:", fake_idx)


class Logits(torch.nn.Module):          # return a plain tensor for the ONNX export
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values):
        return self.m(pixel_values=pixel_values).logits


# ---- export full precision, then 8-bit ----
kwargs = dict(input_names=["pixel_values"], output_names=["logits"],
              dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
              opset_version=14)
dummy = torch.randn(1, 3, 224, 224)
try:
    torch.onnx.export(Logits(model), (dummy,), fp32_path, dynamo=False, **kwargs)
except TypeError:                      # older torch has no dynamo argument
    torch.onnx.export(Logits(model), (dummy,), fp32_path, **kwargs)
quantize_dynamic(fp32_path, q8_path, weight_type=QuantType.QInt8, per_channel=True,
                 op_types_to_quantize=["MatMul"])

# ---- compare on the repo's sample images ----
sess32 = ort.InferenceSession(fp32_path)
sess8 = ort.InferenceSession(q8_path)


def fake_prob(logits):
    e = np.exp(logits - logits.max())
    return float((e / e.sum())[fake_idx])


images = sorted(glob.glob(os.path.join(ROOT, "detection_model", "samples", "*.*")) +
                glob.glob(os.path.join(ROOT, "verification_model", "images", "*.*")) +
                glob.glob(os.path.join(ROOT, "detection_model", "data", "benchmark", "*", "*.*")))
print(f"\n{'image':42s} {'python':>8s} {'onnx32':>8s} {'onnx8':>8s}   (fake probability)")
diffs = []
for path in images:
    if not path.lower().endswith((".png", ".jpg", ".jpeg")):
        continue
    img = Image.open(path).convert("RGB")
    face = crop_face(img)
    x = processor(face if face is not None else img, return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        p_py = fake_prob(model(pixel_values=x).logits[0].numpy())
    p32 = fake_prob(sess32.run(None, {"pixel_values": x.numpy()})[0][0])
    p8 = fake_prob(sess8.run(None, {"pixel_values": x.numpy()})[0][0])
    diffs.append(abs(p8 - p_py))
    name = os.path.relpath(path, ROOT) + ("" if face is not None else " (no face)")
    print(f"{name:42s} {p_py:8.3f} {p32:8.3f} {p8:8.3f}")

worst = max(diffs) if diffs else 0.0
use_q8 = worst <= MAX_DIFF
print(f"\nLargest 8-bit vs Python difference: {worst:.3f} -> "
      f"{'using 8-bit model (~87 MB)' if use_q8 else 'using full-precision model (~343 MB)'}")
os.remove(fp32_path if use_q8 else q8_path)
with open(os.path.join(OUT, "detector.json"), "w") as f:
    json.dump({"dtype": "q8" if use_q8 else "fp32", "max_diff_vs_python": round(worst, 4)}, f)

if UPLOAD:   # put the converted model on Hugging Face so any static host (Netlify etc.) can use it
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(UPLOAD, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(folder_path=OUT, repo_id=UPLOAD, repo_type="model")
    print(f"Uploaded to https://huggingface.co/{UPLOAD}. Set DETECTOR_REPO = '{UPLOAD}' in index.html")
