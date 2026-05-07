import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tensorflow.keras.preprocessing import image_dataset_from_directory

# ======================================================
# ViT CUSTOM LAYERS
# ======================================================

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
        return tf.reshape(patches, [tf.shape(images)[0], -1, patch_dims])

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


# ======================================================
# DATASET (VAL USED AS TEST)
# ======================================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

test_ds = image_dataset_from_directory(
    "dataset/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = test_ds.class_names


# ======================================================
# MODEL PATHS
# ======================================================

models = {
    "EfficientNetV2": "best_model.h5",
    "ViT": "best_model_vit.h5",
    "Hybrid": "best_model_hybrid.h5"
}


# ======================================================
# EVALUATION FUNCTION (FIXED)
# ======================================================

def evaluate_model(model, dataset):
    y_true, y_pred, y_prob = [], [], []

    for images, labels in dataset:
        preds = model.predict(images, verbose=0)

        # 🔑 Handle sigmoid vs softmax automatically
        if preds.shape[1] == 1:  # Sigmoid
            probs = preds.flatten()
            preds_class = (probs > 0.5).astype(int)
        else:  # Softmax
            probs = preds[:, 1]
            preds_class = np.argmax(preds, axis=1)

        y_prob.extend(probs)
        y_pred.extend(preds_class)
        y_true.extend(labels.numpy())

    print("\nClassification Report:")
    print(classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    auc = roc_auc_score(y_true, y_prob)
    print("AUC Score:", round(auc, 4))


# ======================================================
# MAIN LOOP
# ======================================================

for model_name, model_path in models.items():
    print("\n" + "=" * 60)
    print(f"Evaluating {model_name}")
    print("=" * 60)

    if model_name in ["ViT", "Hybrid"]:
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={
                "PatchExtractor": PatchExtractor,
                "PatchEncoder": PatchEncoder
            }
    )
    else:
        model = tf.keras.models.load_model(model_path)

    evaluate_model(model, test_ds)
