import io
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent

# Point this to your actual model inside D:\EPICS\:
#   - SavedModel folder: BASE_DIR / "gramin_saved_model"
#   - Keras 3 file:      BASE_DIR / "gramin_model.keras"
#   - Legacy HDF5 file:  BASE_DIR / "gramin_model.h5"
MODEL_PATH = BASE_DIR / "gramin_saved_model"
LABELS_PATH = BASE_DIR / "labels.json"

# Keep False for MobileNetV3Large(include_preprocessing=True) which expects [0, 255].
# Set True ONLY if your training script manually divided pixels by 255 outside the model.
RESCALE_TO_0_1 = False

CONFIDENCE_PASS = 0.75   # >= 75%: show diagnosis + Module 5 remedies
CONFIDENCE_WARN = 0.50   # 50%-74%: show top-2 candidates + retake prompt
TEMPERATURE = 1.0        # Only used if model outputs raw logits instead of softmax

# Runtime state loaded once on startup
state: dict[str, Any] = {
    "mode": None,          # "keras" or "saved_model"
    "model": None,
    "infer_fn": None,
    "input_key": None,
    "input_dtype": tf.float32,
    "input_size": (224, 224),
    "labels": {},
}


def load_model() -> None:
    target = MODEL_PATH
    # If pointed directly at saved_model.pb, step up to its parent SavedModel directory
    if target.name == "saved_model.pb":
        target = target.parent

    if not target.exists():
        found = [
            str(p.relative_to(BASE_DIR))
            for p in BASE_DIR.rglob("*")
            if p.suffix in {".keras", ".h5"} or p.name == "saved_model.pb"
        ]
        hint = f" Found inside {BASE_DIR}: {found}" if found else ""
        raise FileNotFoundError(f"Model not found at: {target}.{hint}")

    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Labels file not found at: {LABELS_PATH}")

    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        raw_labels = json.load(f)
    state["labels"] = {int(k): str(v) for k, v in raw_labels.items()}

    if target.is_dir():
        # Load TensorFlow SavedModel folder (containing saved_model.pb + variables/)
        loaded = tf.saved_model.load(str(target))
        infer_fn = loaded.signatures["serving_default"]
        input_args, input_kwargs = infer_fn.structured_input_signature

        if input_kwargs:
            input_key = next(iter(input_kwargs))
            spec = input_kwargs[input_key]
        else:
            input_key = None
            spec = input_args[0]

        h = int(spec.shape[1]) if spec.shape[1] else 224
        w = int(spec.shape[2]) if spec.shape[2] else 224

        state.update({
            "mode": "saved_model",
            "model": loaded,
            "infer_fn": infer_fn,
            "input_key": input_key,
            "input_dtype": spec.dtype,
            "input_size": (h, w),
        })
    else:
        # Load .keras or .h5 file
        keras_model = tf.keras.models.load_model(str(target))
        shape = keras_model.input_shape
        if isinstance(shape, list):
            shape = shape[0]
        h = int(shape[1]) if shape[1] else 224
        w = int(shape[2]) if shape[2] else 224

        state.update({
            "mode": "keras",
            "model": keras_model,
            "input_dtype": tf.float32,
            "input_size": (h, w),
        })


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    print(
        f"[Gramin AI] Loaded {MODEL_PATH.name} ({state['mode']}, "
        f"{len(state['labels'])} classes, input {state['input_size']})"
    )
    yield


app = FastAPI(
    title="Gramin AI - Local TensorFlow Inference Server",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")

    height, width = state["input_size"]
    img = img.resize((width, height), Image.Resampling.BILINEAR)

    arr = np.asarray(img, dtype=np.float32)
    if RESCALE_TO_0_1:
        arr = arr / 255.0

    return np.expand_dims(arr, axis=0)


def run_inference(input_tensor: np.ndarray) -> np.ndarray:
    if state["mode"] == "saved_model":
        tf_tensor = tf.constant(input_tensor, dtype=state["input_dtype"])
        key = state["input_key"]
        outputs = state["infer_fn"](**{key: tf_tensor}) if key else state["infer_fn"](tf_tensor)
        return next(iter(outputs.values())).numpy()[0]

    return state["model"](input_tensor, training=False).numpy()[0]


def to_probabilities(raw_output: np.ndarray) -> np.ndarray:
    vec = raw_output.astype(np.float32).flatten()
    if np.all(vec >= 0.0) and np.all(vec <= 1.0) and np.isclose(vec.sum(), 1.0, atol=1e-2):
        return vec
    scaled = (vec - np.max(vec)) / max(TEMPERATURE, 1e-6)
    exps = np.exp(scaled)
    return exps / np.sum(exps)


def derive_status_and_gate(class_name: str, confidence: float) -> tuple[str, str]:
    low_name = class_name.lower()
    if low_name == "not_a_leaf" or confidence < CONFIDENCE_WARN:
        return "invalid", "reject"
    status = "healthy" if "healthy" in low_name else "damaged"
    gate = "pass" if confidence >= CONFIDENCE_PASS else "low_confidence"
    return status, gate


@app.get("/health")
def health_check() -> dict[str, Any]:
    labels = state["labels"]
    h, w = state["input_size"]
    return {
        "status": "ok",
        "mode": state["mode"],
        "model": MODEL_PATH.name,
        "num_classes": len(labels),
        "input_shape": [1, h, w, 3],
        "classes": [labels[i] for i in sorted(labels.keys())],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file received.")

    try:
        input_tensor = preprocess_image(image_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    t0 = time.perf_counter()
    raw_output = run_inference(input_tensor)
    inference_ms = round((time.perf_counter() - t0) * 1000, 2)

    probs = to_probabilities(raw_output)
    top_indices = np.argsort(probs)[::-1][:3]
    labels = state["labels"]

    top_predictions = [
        {
            "class_id": labels.get(int(idx), f"class_{idx}"),
            "confidence": round(float(probs[idx]), 4),
        }
        for idx in top_indices
    ]

    best = top_predictions[0]
    status, gate = derive_status_and_gate(best["class_id"], best["confidence"])

    return {
        "class_id": best["class_id"],
        "status": status,
        "confidence": best["confidence"],
        "gate": gate,
        "top_predictions": top_predictions,
        "inference_ms": inference_ms,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)