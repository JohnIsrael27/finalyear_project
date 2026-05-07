import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

# ---------------- CONFIG ----------------
MODEL_PATH = "best_model.h5"
IMG_SIZE = (224, 224)

# 👇 CHANGE THIS TO ANY IMAGE YOU WANT TO TEST
IMAGE_PATH = r"C:\Users\John Israel\Desktop\Project\dataset\train\normal\54.jpg"
# ---------------------------------------


# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load & preprocess image
img = tf.keras.preprocessing.image.load_img(
    IMAGE_PATH, target_size=IMG_SIZE
)
img_array = tf.keras.preprocessing.image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

# EfficientNetV2 preprocessing
img_array = tf.keras.applications.efficientnet_v2.preprocess_input(img_array)

# Prediction
prediction = model.predict(img_array)[0][0]

# Class decision
if prediction >= 0.5:
    label = "Normal (No Ulcer)"
    confidence = prediction * 100
else:
    label = "Abnormal (Ulcer Detected)"
    confidence = (1 - prediction) * 100

# Display result
plt.figure()
plt.imshow(img)
plt.axis("off")
plt.title(f"{label}\nConfidence: {confidence:.2f}%")
plt.show()

# Print result
print("Prediction Result")
print("-----------------")
print(f"Class      : {label}")
print(f"Confidence : {confidence:.2f}%")
