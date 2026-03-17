import os
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib  # For saving the model

# === CONFIGURATION ===
dataset_path = r"C:\Users\abdul\Downloads\archive (1)\PlantVillage"  # <-- Your path
image_size = (64, 64)  # Resize images for fast training

# === LOAD DATA ===
print("🔍 Loading dataset...")
X = []
y = []

for class_name in os.listdir(dataset_path):
    class_dir = os.path.join(dataset_path, class_name)
    if not os.path.isdir(class_dir):
        continue
    for img_name in os.listdir(class_dir):
        img_path = os.path.join(class_dir, img_name)
        try:
            img = Image.open(img_path).convert("RGB")
            img = img.resize(image_size)
            img_array = np.array(img).flatten()  # Convert image to 1D feature vector
            X.append(img_array)
            y.append(class_name)
        except Exception as e:
            print(f"⚠️ Skipping {img_path} — {e}")

X = np.array(X)
y = np.array(y)

print(f"✅ Loaded {len(X)} images across {len(set(y))} classes.")

# === ENCODE LABELS ===
le = LabelEncoder()
y_encoded = le.fit_transform(y)
class_names = le.classes_

# === TRAIN-TEST SPLIT ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# === TRAIN SVM MODEL ===
print("🚀 Training SVM classifier...")
svm = SVC(kernel='rbf', C=1.0, gamma='scale')
svm.fit(X_train, y_train)

# === EVALUATE MODEL ===
print("📊 Evaluating model...")
y_pred = svm.predict(X_test)
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=class_names)

print(f"\n🎯 Accuracy: {acc * 100:.2f}%")
print("📋 Classification Report:")
print(report)

# === OPTIONAL: SAVE THE MODEL ===
model_path = "svm_plant_disease_model.pkl"
joblib.dump(svm, model_path)
print(f"\n💾 SVM model saved to: {model_path}")
