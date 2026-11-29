"""Runs the trained AgriLens rice classifier (an ONNX file) on the CPU.

No PyTorch is needed. The three files from Colab go in the `models` folder:
    models/agrilens_rice.onnx    the trained model
    models/labels.json           the class names (kept for reference)
    models/config.json           image size, normalisation numbers and the confidence threshold

The preprocessing below is identical to `preprocess_pil` in the training notebook.
If the two ever differ, accuracy drops, so do not change one without the other.
"""
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL_DIR = Path(__file__).parent / "models"
MODEL_FILE = "agrilens_rice.onnx"


class RiceClassifier:
    def __init__(self, model_dir=MODEL_DIR):
        import onnxruntime as ort

        model_dir = Path(model_dir)
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.classes = list(config["classes"])
        self.image_size = int(config["image_size"])
        self.resize_short = int(config["resize_short"])
        self.mean = np.array(config["mean"], dtype=np.float32)
        self.std = np.array(config["std"], dtype=np.float32)
        self.threshold = float(config["confidence_threshold"])
        # Optional settings (add them to config.json to change them):
        #   trust_without_check : from this confidence the model's answer is accepted WITHOUT asking Gemini (default 0.90)
        #   use_gemini_fallback : when the model is not sure, let Gemini try to identify the problem (default true)
        self.trust_without_check = max(float(config.get("trust_without_check", 0.90)), self.threshold)
        self.use_gemini_fallback = bool(config.get("use_gemini_fallback", True))
        self.metrics = config.get("metrics", {})

        self.session = ort.InferenceSession(str(model_dir / MODEL_FILE), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        n_outputs = self.session.get_outputs()[0].shape[-1]
        if isinstance(n_outputs, int) and n_outputs != len(self.classes):
            raise ValueError(f"Model has {n_outputs} outputs but config.json lists {len(self.classes)} classes.")

    def preprocess(self, image_bytes):
        """Photo bytes -> float32 array of shape (1, 3, H, W)."""
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        scale = self.resize_short / min(w, h)
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
        w, h = img.size
        left, top = (w - self.image_size) // 2, (h - self.image_size) // 2
        img = img.crop((left, top, left + self.image_size, top + self.image_size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return arr.transpose(2, 0, 1)[None].astype(np.float32)

    def predict(self, image_bytes):
        """Returns the best class, its probability, and the full ranking."""
        logits = self.session.run(None, {self.input_name: self.preprocess(image_bytes)})[0][0].astype(np.float64)
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        order = np.argsort(-probs)
        ranking = [(self.classes[i], float(probs[i])) for i in order]
        return {
            "top": ranking[0][0],
            "confidence": ranking[0][1],
            "ranking": ranking,
            "probs": {name: float(p) for name, p in zip(self.classes, probs)},
        }


def try_load_classifier(model_dir=MODEL_DIR):
    """Returns (classifier or None, message). Never crashes, so the app still works without the model."""
    try:
        return RiceClassifier(model_dir), ""
    except FileNotFoundError:
        return None, "Model files were not found in the 'models' folder."
    except ImportError:
        return None, "The 'onnxruntime' package is not installed (run: pip install onnxruntime)."
    except Exception as error:  # noqa: BLE001
        return None, f"The model could not be loaded: {error}"