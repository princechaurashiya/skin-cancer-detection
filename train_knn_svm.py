import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import joblib

from dataset_loader import load_images_from_csv
from features import extract_features
from utils import print_report, plot_confusion

# Paths
train_csv = "isic 2016/ISBI2016_ISIC_Part3B_Training_GroundTruth.csv"
train_images_dir = "isic 2016/ISBI2016_ISIC_Part1_Training_Data/"

# Step 1: Load data
print("Loading training data...")
X, y = load_images_from_csv(train_csv, train_images_dir, img_size=(64, 64))

# Step 2: Extract features
print("Extracting features...")
X = extract_features(X, method="hist")  # try "raw" or "hist"
y = np.array(y)

# Step 3: Train-test split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Normalize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# Step 5A: Train SVM
svm = SVC(kernel="linear", probability=True)
svm.fit(X_train, y_train)
y_pred_svm = svm.predict(X_val)
print_report(y_val, y_pred_svm, "SVM")
plot_confusion(y_val, y_pred_svm, "SVM Confusion Matrix")

# Step 5B: Train KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_val)
print_report(y_val, y_pred_knn, "KNN")
plot_confusion(y_val, y_pred_knn, "KNN Confusion Matrix")

# Save models
joblib.dump(knn, 'knn_model.pkl')
joblib.dump(svm, 'svm_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
