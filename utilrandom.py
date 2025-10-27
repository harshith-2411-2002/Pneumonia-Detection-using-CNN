# utilrandom.py
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import DepthwiseConv2D

# ---- Optional legacy shim for H5 fallback (drops unsupported 'groups') ----
class DepthwiseConv2DCompat(DepthwiseConv2D):
    def __init__(self, *args, **kwargs):
        kwargs.pop("groups", None)
        super().__init__(*args, **kwargs)

np.set_printoptions(suppress=True)

_MODEL = None
_INPUT_SHAPE = (224, 224, 3)  # adjust if your random model expects a different size

def _wrap_tfsmlayer_as_model(saved_dir: Path):
    """
    Build a keras.Model that calls the SavedModel via TFSMLayer.
    Auto-detects the available endpoint if 'serving_default' is not present.
    """
    # Try the common endpoint first
    endpoint = "serving_default"
    try:
        layer = keras.layers.TFSMLayer(str(saved_dir), call_endpoint=endpoint)
    except Exception:
        # Discover available endpoints and pick the first
        imported = tf.saved_model.load(str(saved_dir))
        sigs = list(imported.signatures.keys())
        if not sigs:
            raise RuntimeError(f"No callable endpoints found in SavedModel at {saved_dir}")
        endpoint = sigs[0]
        layer = keras.layers.TFSMLayer(str(saved_dir), call_endpoint=endpoint)

    # Wrap into a Keras Model so we can do model.predict(x)
    inp = keras.Input(shape=_INPUT_SHAPE, dtype=tf.float32)
    out = layer(inp)
    if isinstance(out, dict):
        # Choose first tensor if a dict is returned
        out = next(iter(out.values()))
    return keras.Model(inp, out), endpoint

def _get_model():
    """Prefer SavedModel folder; if missing, fall back to legacy .h5 with shim."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    saved_dir = Path("keras_model_random_saved")
    h5_path   = Path("keras_model_random.h5")

    if saved_dir.exists() and saved_dir.is_dir():
        _MODEL, endpoint = _wrap_tfsmlayer_as_model(saved_dir)
        print(f"[utilrandom] Loaded SavedModel via TFSMLayer (endpoint='{endpoint}')")
    elif h5_path.exists():
        _MODEL = load_model(
            h5_path,
            compile=False,
            custom_objects={"DepthwiseConv2D": DepthwiseConv2DCompat},
        )
        print("[utilrandom] Loaded legacy .h5 with DepthwiseConv2D shim")
    else:
        raise FileNotFoundError(
            f"Neither '{saved_dir}/' nor '{h5_path}' exists in {Path.cwd()}"
        )
    return _MODEL

def _get_labels():
    lbl_path = Path("labels_random.txt")
    if not lbl_path.exists():
        return []
    with lbl_path.open("r", encoding="utf-8") as f:
        return [ln.strip().split(maxsplit=1)[-1] for ln in f if ln.strip()]

def find_out(image: Image.Image) -> str:
    model = _get_model()
    class_names = _get_labels()

    # Preprocess to match training: RGB, 224x224, scale to [-1, 1]
    img = ImageOps.fit(image.convert("RGB"), (_INPUT_SHAPE[0], _INPUT_SHAPE[1]), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32)
    arr = (arr / 127.5) - 1.0
    x = np.expand_dims(arr, axis=0)  # (1, H, W, 3)

    pred = model.predict(x)
    idx = int(np.argmax(pred, axis=-1)[0])
    name = class_names[idx] if idx < len(class_names) else f"class {idx}"
    return name
