import os
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

dataset = "train"

img_size = 128
limit = 200

x = []
y = []

categories = ["Cat", "Dog"]
 
print("=" * 50)
print("Loading Images...")
print("=" * 50)

for label, category in enumerate(categories):

    folder_path = os.path.join(dataset, category)

    files = os.listdir(folder_path)[:limit]

    print(f"\nLoading {category} images...")

    for file in tqdm(files):

        img_path = os.path.join(folder_path, file)

        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (img_size, img_size))

        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        img = img.flatten()

        x.append(img)
        y.append(label)

X = np.array(x)
y = np.array(y)

print("\nDataset Shape:", X.shape)
print("Labels Shape:", y.shape)

if len(X) == 0:
    print("No images loaded!")
    exit()


X = X / 255.0



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining SVM Model...")

svm_model = SVC(
    kernel='rbf',
    C=10,
    gamma='scale'
)

svm_model.fit(X_train, y_train)

print("Model Training Completed!")

y_pred = svm_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print("Model Accuracy:", round(accuracy * 100, 2), "%")
print("=" * 50)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

plt.figure(figsize=(12, 8))

for i in range(6):

    plt.subplot(2, 3, i + 1)

    img = X_test[i].reshape(img_size, img_size)

    prediction = svm_model.predict([X_test[i]])[0]

    label = "Dog" if prediction == 1 else "Cat"

    plt.imshow(img, cmap='gray')
    plt.title(f"Predicted: {label}")
    plt.axis("off")

plt.tight_layout()
plt.show()


plt.scatter(
    X[:,0],
    X[:,1],
    c=y,
    cmap='coolwarm',
    s=60
)
plt.title("prediction model")
plt.show()