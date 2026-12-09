import json
import os
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# --- 1. Configuration ---
DATA_DIR = Path("gramin_dataset")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE

# --- 2. Load Datasets ---
train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    seed=SEED,
    shuffle=True,
)
val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR / "val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
)
test_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR / "test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
)

class_names = train_ds.class_names
num_classes = len(class_names)

# Save label mapping for Module 5 (Smart Remedy Engine)
with open("labels.json", "w", encoding="utf-8") as f:
    json.dump({i: name for i, name in enumerate(class_names)}, f, indent=2)

# Compute class weights from folder counts to handle imbalanced datasets
counts = [len(list((DATA_DIR / "train" / c).glob("*"))) for c in class_names]
total = sum(counts)
class_weights = {i: total / (num_classes * max(cnt, 1)) for i, cnt in enumerate(counts)}

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# --- 3. Build Model (MobileNetV3-Large) ---
# Note: MobileNetV3Large includes its own preprocessing expecting [0, 255] pixels.
# Do NOT add Rescaling(1./255) before it.
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),
], name="field_augmentation")

base_model = keras.applications.MobileNetV3Large(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
    include_preprocessing=True,
)
base_model.trainable = False  # Stage 1: freeze pretrained backbone

inputs = keras.Input(shape=(*IMG_SIZE, 3), name="leaf_image")
x = data_augmentation(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
# Output raw logits (no softmax yet) so Temperature Scaling calibration is easy later
logits = layers.Dense(num_classes, name="disease_logits")(x)
model = keras.Model(inputs, logits, name="gramin_crop_v1")

# --- 4. Stage 1 Training: Classification Head Only ---
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
]

print("Stage 1: Training classification head...")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    class_weight=class_weights,
    callbacks=callbacks,
)

# --- 5. Stage 2 Fine-Tuning: Unfreeze Top Backbone Layers ---
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

print("Stage 2: Fine-tuning top 30 backbone layers...")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    class_weight=class_weights,
    callbacks=callbacks,
)

# Evaluate on held-out test set
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test Accuracy: {test_acc:.4f}")

# --- 6. Export for Offline Mobile (LiteRT / TFLite FP16) ---
# Wrap with softmax for final mobile inference (replace 1.0 with calibrated T after validation)
TEMPERATURE = 1.0
prob_output = layers.Softmax(name="confidence_scores")(model.output / TEMPERATURE)
export_model = keras.Model(model.input, prob_output)

export_model.export("gramin_saved_model")  # Keras 3 compatible SavedModel export

converter = tf.lite.TFLiteConverter.from_saved_model("gramin_saved_model")
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]
tflite_model = converter.convert()

with open("gramin_crop_mp_fp16.tflite", "wb") as f:
    f.write(tflite_model)

print(f"Exported mobile model size: {os.path.getsize('gramin_crop_mp_fp16.tflite') / 1e6:.2f} MB")