import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
MODEL_PATH = "best_model_vit.h5"
IMG_SIZE = 224
PATCH_SIZE = 16
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2

IMAGE_PATH = r"C:\Users\John Israel\Desktop\Project\dataset\train\abnormal\9.jpg"


# ---------------- PATCH EXTRACTOR ----------------
class PatchExtractor(tf.keras.layers.Layer):
    def __init__(self, patch_size, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        batch_size = tf.shape(images)[0]

        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID"
        )

        patch_dim = tf.shape(patches)[-1]
        num_patches = tf.shape(patches)[1] * tf.shape(patches)[2]

        return tf.reshape(patches, [batch_size, num_patches, patch_dim])


# ---------------- PATCH ENCODER ----------------
class PatchEncoder(tf.keras.layers.Layer):
    def __init__(self, num_patches, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.projection = tf.keras.layers.Dense(projection_dim)
        self.position_embedding = tf.keras.layers.Embedding(
            input_dim=num_patches,
            output_dim=projection_dim
        )

    def call(self, patches):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        return self.projection(patches) + self.position_embedding(positions)


# ---------------- LOAD MODEL ----------------
model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "PatchExtractor": PatchExtractor,
        "PatchEncoder": PatchEncoder,
    }
)

# ---------------- LOAD & PREPROCESS IMAGE ----------------
img = tf.keras.preprocessing.image.load_img(
    IMAGE_PATH, target_size=(IMG_SIZE, IMG_SIZE)
)

img_array = tf.keras.preprocessing.image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# ---------------- PREDICTION (🔥 FIXED) ----------------
prediction = model(img_array, training=False).numpy()[0][0]

# ---------------- CLASS DECISION ----------------
if prediction >= 0.5:
    label = "Normal (No Ulcer)"
else:
    label = "Abnormal (Ulcer Detected)"

confidence = max(prediction, 1 - prediction) * 100

# ---------------- DISPLAY ----------------
plt.figure(figsize=(4, 4))
plt.imshow(img)
plt.axis("off")
plt.title(f"{label}\nConfidence: {confidence:.2f}%")
plt.show()

# ---------------- PRINT ----------------
print("\nPrediction Result")
print("-----------------")
print(f"Raw Output : {prediction:.4f}")
print(f"Class      : {label}")
print(f"Confidence : {confidence:.2f}%")
