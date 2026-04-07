import cv2
import numpy as np
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ====== EKSTRAKSI FITUR ======
def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

    img = cv2.resize(img, (200, 200))

    # ===== SEGMENTASI HSV =====
    hsv_full = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 50, 50])
    upper = np.array([180, 255, 255])
    mask = cv2.inRange(hsv_full, lower, upper)

    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # ===== CONTOUR TERBESAR =====
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return None

    c = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(c)
    fruit = img[y:y+h, x:x+w]

    if fruit.size == 0:
        return None

    fruit = cv2.resize(fruit, (100, 100))

    # ===== HSV =====
    hsv = cv2.cvtColor(fruit, cv2.COLOR_BGR2HSV)
    H_avg = np.mean(hsv[:,:,0])
    S_avg = np.mean(hsv[:,:,1])
    V_avg = np.mean(hsv[:,:,2])

    # ===== HISTOGRAM =====
    hist_h = np.histogram(hsv[:,:,0], bins=8, range=(0,180))[0]
    hist_s = np.histogram(hsv[:,:,1], bins=8, range=(0,256))[0]
    hist_v = np.histogram(hsv[:,:,2], bins=8, range=(0,256))[0]
    hist_features = np.concatenate([hist_h, hist_s, hist_v])

    # ===== TEKSTUR =====
    gray_fruit = cv2.cvtColor(fruit, cv2.COLOR_BGR2GRAY)
    texture = np.var(gray_fruit)

    # ===== EDGE =====
    edges = cv2.Canny(gray_fruit, 100, 200)
    edge_density = np.sum(edges > 0) / (100*100)

    # ===== HOG (PEMBEDA UTAMA) =====
    winSize = (100,100)
    blockSize = (20,20)
    blockStride = (10,10)
    cellSize = (10,10)
    nbins = 9

    hog = cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins)
    hog_features = hog.compute(gray_fruit)
    hog_features = hog_features.flatten()[:100]  # ambil 100 biar ringan

    # ===== BENTUK =====
    area = cv2.contourArea(c)
    aspect_ratio = w / h

    return [H_avg, S_avg, V_avg,
            area, aspect_ratio,
            texture, edge_density] + list(hist_features) + list(hog_features)


# ====== LOAD DATA ======
dataset_path = "dataset"
categories = ["Apel", "Jeruk", "Strawberry"]

X = []
y = []

for label in categories:
    folder = os.path.join(dataset_path, label)

    for file in os.listdir(folder):
        if file.endswith(".jpg") or file.endswith(".png"):
            path = os.path.join(folder, file)

            feat = extract_features(path)
            if feat is not None:
                X.append(feat)
                y.append(label)

X = np.array(X)
y = np.array(y)

print("Total data:", len(X))


# ====== NORMALISASI ======
scaler = StandardScaler()
X = scaler.fit_transform(X)


# ====== CROSS VALIDATION (AKURASI REAL) ======
knn = KNeighborsClassifier(n_neighbors=5, weights='distance')
scores = cross_val_score(knn, X, y, cv=5)

print("Cross-validation accuracy:", scores.mean())


# ====== TRAIN FINAL ======
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

print("Test accuracy:", accuracy_score(y_test, y_pred))


# ====== CONFUSION MATRIX ======
cm = confusion_matrix(y_test, y_pred, labels=categories)

plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks(range(len(categories)), categories)
plt.yticks(range(len(categories)), categories)

for i in range(len(categories)):
    for j in range(len(categories)):
        plt.text(j, i, cm[i, j], ha='center', va='center')

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# ====== PREDIKSI GAMBAR BARU ======
def predict_image(image_path):
    feat = extract_features(image_path)
    if feat is None:
        print("Gagal baca gambar")
        return

    feat = scaler.transform([feat])
    pred = knn.predict(feat)[0]

    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.imshow(img)
    plt.title(f"Prediksi: {pred}")
    plt.axis('off')
    plt.show()


# ====== TEST ======
predict_image("test.jpg")