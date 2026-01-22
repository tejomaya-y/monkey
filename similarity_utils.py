import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os

# Load embeddings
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
    x = x.reshape((1,) + x.shape)
    x = preprocess_input(x)
    return model.predict(x, verbose=0)[0]

def find_similar_images(query_image, top_k=5):
    query_vec = get_embedding(query_image)
    sims = cosine_similarity([query_vec], embeddings)[0]
    top_idx = sims.argsort()[-top_k:][::-1]

    results = []
    for i in top_idx:
        results.append({
            "path": paths[i],
            "score": round(float(sims[i]), 3)
        })
    return results
