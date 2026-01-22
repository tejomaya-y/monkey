import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

DATASET_PATH = r"C:\Users\Prakyath tej\.cache\kagglehub\datasets\slothkong\10-monkey-species\versions\2"
TRAIN_DIR = os.path.join(DATASET_PATH, "training", "training")

IMG_SIZE = (224, 224)

# Load base model as feature extractor
model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",   # IMPORTANT → gives 1280-dim vector
    input_shape=(224, 224, 3)
)

embeddings = []
image_paths = []
labels = []

for class_name in os.listdir(TRAIN_DIR):
    class_path = os.path.join(TRAIN_DIR, class_name)
    for img_name in os.listdir(class_path):
        img_path = os.path.join(class_path, img_name)

        img = image.load_img(img_path, target_size=IMG_SIZE)
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)

        vec = model.predict(x, verbose=0)[0]

        embeddings.append(vec)
        image_paths.append(img_path)
        labels.append(class_name)

embeddings = np.array(embeddings)

os.makedirs("embeddings", exist_ok=True)
np.save("embeddings/vectors.npy", embeddings)
np.save("embeddings/paths.npy", image_paths)
np.save("embeddings/labels.npy", labels)

print("✅ Embeddings saved")
print("Total images:", len(embeddings))
print("Vector shape:", embeddings.shape)
