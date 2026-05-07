from tensorflow.keras.models import load_model
from tensorflow.keras.utils import plot_model

# Load your trained model
model = load_model("best_model.h5")

# Save architecture diagram
plot_model(
    model,
    to_file="efficientnetv2_architecture.png",
    show_shapes=True,
    show_layer_names=True,
    dpi=200
)

print("✅ Model architecture image saved as efficientnetv2_architecture.png")
