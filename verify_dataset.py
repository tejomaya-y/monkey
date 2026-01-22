import os

# ✅ LOCAL CACHED PATH (already downloaded)
DATASET_PATH = r"C:\Users\Prakyath tej\.cache\kagglehub\datasets\slothkong\10-monkey-species\versions\2"

train_dir = os.path.join(DATASET_PATH, "training", "training")
val_dir = os.path.join(DATASET_PATH, "validation", "validation")

print("📁 Dataset root contents:")
print(os.listdir(DATASET_PATH))

print("\n📂 Training classes:")
print(os.listdir(train_dir))

print("\n📂 Validation classes:")
print(os.listdir(val_dir))

sample_class = os.listdir(train_dir)[0]
print(
    f"\n🖼 Images in {sample_class}:",
    len(os.listdir(os.path.join(train_dir, sample_class)))
)
