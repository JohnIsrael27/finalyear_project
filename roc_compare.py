import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import os

# ---------------- CONFIG ----------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
DATASET_DIR = "dataset/val"   # using validation as test
# ---------------------------------------


# --------- ViT Custom Layers ---------
class PatchExtractor(tf.keras.layers.Layer):
    def __init__(self, patch_size=16, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = patches.shape[-1]
        patches = tf.reshape(patches, [tf.shape(images)[0], -1, patch_dims])
        return patches

    def get_config(self):
        config = super().get_config()
        config.update({"patch_size": self.patch_size})
        return config


class PatchEncoder(tf.keras.layers.Layer):
    def __init__(self, num_patches=196, projection_dim=768, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.projection_dim = projection_dim
        self.projection = tf.keras.layers.Dense(projection_dim)
        self.position_embedding = tf.keras.layers.Embedding(
            input_dim=num_patches, output_dim=projection_dim
        )

    def call(self, patches):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        return self.projection(patches) + self.position_embedding(positions)

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_patches": self.num_patches,
            "projection_dim": self.projection_dim
        })
        return config
# -------------------------------------


# Load dataset
test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

y_true = np.concatenate([y.numpy() for _, y in test_ds])

# Models to compare
models = {
    "EfficientNetV2": "best_model.h5",
    "ViT": "best_model_vit.h5",
    "Hybrid": "best_model_hybrid.h5"
}

plt.figure(figsize=(8, 6))

for name, path in models.items():
    if name in ["ViT", "Hybrid"]:
        model = tf.keras.models.load_model(
            path,
            custom_objects={
                "PatchExtractor": PatchExtractor,
                "PatchEncoder": PatchEncoder
            }
        )
    else:
        model = tf.keras.models.load_model(path)

    y_prob = []
    for x, _ in test_ds:
        preds = model.predict(x, verbose=0)
        y_prob.extend(preds.ravel())   # sigmoid output

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.4f})")


# Plot styling
plt.xlim(0.0, 0.2)
plt.ylim(0.9, 1.01)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison of Models")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.show()
