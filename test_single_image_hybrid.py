import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

MODEL_PATH = "best_model_hybrid.h5"
IMG_SIZE = (224, 224)
IMAGE_PATH = r"C:\Users\John Israel\Desktop\Project\DFU\Patches\Normal\2.jpg"

# ---------------- CUSTOM LAYERS ----------------
class PatchExtractor(tf.keras.layers.Layer):
    def __init__(self, patch_size=16, **kwargs):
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
        patch_dims = patches.shape[-1]
        return tf.reshape(patches, [batch_size, -1, patch_dims])

class PatchEncoder(tf.keras.layers.Layer):
    def __init__(self, num_patches=196, projection_dim=256, **kwargs):
        super().__init__(**kwargs)
        self.projection = tf.keras.layers.Dense(projection_dim)
        self.position_embedding = tf.keras.layers.Embedding(num_patches, projection_dim)

    def call(self, patches):
        positions = tf.range(start=0, limit=tf.shape(patches)[1])
        return self.projection(patches) + self.position_embedding(positions)

# ---------------- LOAD MODEL ----------------
model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "PatchExtractor": PatchExtractor,
        "PatchEncoder": PatchEncoder,
    }
)

# ---------------- LOAD IMAGE ----------------
img = tf.keras.preprocessing.image.load_img(IMAGE_PATH, target_size=IMG_SIZE)
img_array = tf.keras.preprocessing.image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# ⚠️ APPLY SAME AUGMENTATION ONCE (CRITICAL FIX)
augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])

img_array = augment(img_array, training=True)

# ---------------- PREDICT ----------------
pred = model.predict(img_array)[0][0]

# Correct label logic
if pred >= 0.5:
    label = "Normal (No Ulcer)"
    confidence = pred * 100
else:
    label = "Abnormal (Ulcer Detected)"
    confidence = (1 - pred) * 100

# ---------------- DISPLAY ----------------
plt.imshow(img)
plt.axis("off")
plt.title(f"{label}\nConfidence: {confidence:.2f}%")
plt.show()

print("\nRaw Output:", pred)
print("Prediction:", label)
