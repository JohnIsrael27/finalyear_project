import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import os

# ---------------- CONFIG ----------------
IMG_SIZE = 224
PATCH_SIZE = 16
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2

PROJECTION_DIM = 256
NUM_HEADS = 4
TRANSFORMER_LAYERS = 4
MLP_DIM = 512

BATCH_SIZE = 8
EPOCHS = 25
DATASET_DIR = "dataset"
# ---------------------------------------


# ---------------- DATA ----------------
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "train"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "val"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "test"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)


# ---------------- AUGMENTATION ----------------
augment = tf.keras.Sequential([
    layers.Rescaling(1./255),
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])


# ---------------- ViT COMPONENTS ----------------
class PatchExtractor(layers.Layer):
    def __init__(self, patch_size):
        super().__init__()
        self.patch_size = patch_size

    def call(self, images):
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID"
        )
        return tf.reshape(patches, [-1, NUM_PATCHES, patches.shape[-1]])


class PatchEncoder(layers.Layer):
    def __init__(self, num_patches, projection_dim):
        super().__init__()
        self.projection = layers.Dense(projection_dim)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches,
            output_dim=projection_dim
        )

    def call(self, patches):
        positions = tf.range(start=0, limit=NUM_PATCHES)
        return self.projection(patches) + self.position_embedding(positions)


def vit_branch(inputs):
    patches = PatchExtractor(PATCH_SIZE)(inputs)
    x = PatchEncoder(NUM_PATCHES, PROJECTION_DIM)(patches)

    for _ in range(TRANSFORMER_LAYERS):
        x1 = layers.LayerNormalization(epsilon=1e-6)(x)
        attn = layers.MultiHeadAttention(
            num_heads=NUM_HEADS,
            key_dim=PROJECTION_DIM
        )(x1, x1)
        x2 = layers.Add()([attn, x])

        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        mlp = layers.Dense(MLP_DIM, activation="gelu")(x3)
        mlp = layers.Dense(PROJECTION_DIM)(mlp)

        x = layers.Add()([mlp, x2])

    x = layers.LayerNormalization(epsilon=1e-6)(x)
    return layers.GlobalAveragePooling1D()(x)


# ---------------- HYBRID MODEL ----------------
inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = augment(inputs)

# CNN branch
cnn_base = EfficientNetV2B0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
cnn_base.trainable = False

cnn_features = cnn_base(x, training=False)
cnn_features = layers.GlobalAveragePooling2D()(cnn_features)

# ViT branch
vit_features = vit_branch(x)

# Feature fusion
combined = layers.Concatenate()([cnn_features, vit_features])
combined = layers.BatchNormalization()(combined)
combined = layers.Dense(256, activation="relu")(combined)
combined = layers.Dropout(0.5)(combined)

outputs = layers.Dense(1, activation="sigmoid")(combined)

model = models.Model(inputs, outputs)

# ---------------- COMPILE ----------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc")
    ]
)

model.summary()

# ---------------- TRAIN ----------------
callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True),
    ModelCheckpoint("best_model_hybrid.h5", save_best_only=True)
]

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ---------------- EVALUATION ----------------
print("\nEvaluating Hybrid Model...\n")
test_loss, test_acc, test_prec, test_rec, test_auc = model.evaluate(test_ds)

print(f"Accuracy : {test_acc:.4f}")
print(f"Precision: {test_prec:.4f}")
print(f"Recall   : {test_rec:.4f}")
print(f"AUC      : {test_auc:.4f}")

y_true, y_pred = [], []
for images, labels in test_ds:
    preds = model.predict(images)
    y_true.extend(labels.numpy())
    y_pred.extend((preds > 0.5).astype(int))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["Normal", "Abnormal"]))

print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
