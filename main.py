import pandas as pd
import numpy as np
import cv2
import os
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from skimage.feature import hog

# 1. Load dataset
train = pd.read_csv("sign_mnist_train.csv")
test = pd.read_csv("sign_mnist_test.csv")

y_train = train['label'].values
X_train_raw = train.drop('label', axis=1).values

y_test = test['label'].values
X_test_raw = test.drop('label', axis=1).values

# 2. Feature extraction
def extract_hog(data):
    hog_features = []
    for img_pixels in data:
        img = img_pixels.reshape(28, 28).astype('uint8')
        fd = hog(img, orientations=9, pixels_per_cell=(8, 8), 
                 cells_per_block=(2, 2), visualize=False)
        hog_features.append(fd)
    return np.array(hog_features)

X_train_hog = extract_hog(X_train_raw)
X_test_hog = extract_hog(X_test_raw)

# 3. Training
model_svm = SVC(kernel='linear', probability=True)
model_svm.fit(X_train_hog, y_train)

y_pred = model_svm.predict(X_test_hog)
print(f"Selesai! Akurasi Model SVM: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# 4. ROI
cap = cv2.VideoCapture(0)

label_map = {i: chr(65 + i) for i in range(25)}

print("Tekan 'q' untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)

    x, y, w, h = 100, 100, 250, 250 

    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(frame, "Letakkan Tangan di Sini", (x, y-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    roi = frame[y:y+h, x:x+w]

    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_resized = cv2.resize(roi_gray, (28, 28))

    feat_hog = hog(roi_resized, orientations=9, pixels_per_cell=(8, 8), 
                   cells_per_block=(2, 2), visualize=False).reshape(1, -1)

    prediction = model_svm.predict(feat_hog)
    hasil_huruf = label_map.get(prediction[0], "?")

    cv2.putText(frame, f"Prediksi: {hasil_huruf}", (x, y+h+40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)

    cv2.imshow("Hand Sign Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()