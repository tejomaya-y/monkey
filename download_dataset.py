import kagglehub
import os

# Download dataset
path = kagglehub.dataset_download("slothkong/10-monkey-species")

print("✅ Dataset downloaded at:")
print(path)

print("\n📂 Dataset contents:")
print(os.listdir(path))
