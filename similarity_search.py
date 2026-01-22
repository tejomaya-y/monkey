import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics.pairwise import cosine_similarity
import sys

# Load saved data
embeddings = np.load("embeddings/vectors.npy")
paths = np.load("embeddings/paths.npy")

model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(224, 224, 3)
)

def get_embedding(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    return model.predict(x, verbose=0)[0]

query_img = sys.argv[1]
query_vec = get_embedding(query_img)

sims = cosine_similarity([query_vec], embeddings)[0]
top_idx = sims.argsort()[-5:][::-1]

print("\n🔍 Most similar images:")
for i in top_idx:
    print(paths[i], " | similarity:", round(float(sims[i]), 3))
