import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from dataset_loader import load_images_from_csv
from features import extract_features
from utils import print_report, plot_confusion

def evaluate_on_real_test():
    """
    Real test data पर trained models को evaluate करता है
    """
    
    # Paths for test data
    test_csv = "isic 2016/ISBI2016_ISIC_Part3B_Test_GroundTruth.csv"
    test_images_dir = "isic 2016/ISBI2016_ISIC_Part1_Test_Data/"
    
    # Training data paths (models को train करने के लिए)
    train_csv = "isic 2016/ISBI2016_ISIC_Part3B_Training_GroundTruth.csv"
    train_images_dir = "isic 2016/ISBI2016_ISIC_Part1_Training_Data/"
    
    print("="*50)
    print("REAL TEST DATA EVALUATION")
    print("="*50)
    
    # Step 1: Load training data (पूरा training data use करेंगे)
    print("Loading training data...")
    X_train, y_train = load_images_from_csv(train_csv, train_images_dir, img_size=(64, 64))
    
    # Step 2: Load test data
    print("Loading test data...")
    X_test, y_test = load_images_from_csv(test_csv, test_images_dir, img_size=(64, 64))
    
    # Step 3: Extract features
    print("Extracting features from training data...")
    X_train = extract_features(X_train, method="hist")
    y_train = np.array(y_train)
    
    print("Extracting features from test data...")
    X_test = extract_features(X_test, method="hist")
    y_test = np.array(y_test)
    
    # Step 4: Normalize (training data पर fit करके test data को transform करेंगे)
    print("Normalizing data...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Training labels distribution: {np.bincount(y_train)}")
    print(f"Test labels distribution: {np.bincount(y_test)}")
    
    # Step 5A: Train और Test SVM (पूरे training data पर)
    print("\n" + "="*30)
    print("TRAINING SVM ON FULL DATA...")
    print("="*30)
    svm = SVC(kernel="linear", probability=True)
    svm.fit(X_train, y_train)
    
    print("Testing SVM on real test data...")
    y_pred_svm = svm.predict(X_test)
    print_report(y_test, y_pred_svm, "SVM (Real Test)")
    plot_confusion(y_test, y_pred_svm, "SVM - Real Test Data")
    
    # Step 5B: Train और Test KNN (पूरे training data पर)
    print("\n" + "="*30)
    print("TRAINING KNN ON FULL DATA...")
    print("="*30)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    
    print("Testing KNN on real test data...")
    y_pred_knn = knn.predict(X_test)
    print_report(y_test, y_pred_knn, "KNN (Real Test)")
    plot_confusion(y_test, y_pred_knn, "KNN - Real Test Data")
    
    # Step 6: Save trained models
    print("\n" + "="*30)
    print("SAVING MODELS...")
    print("="*30)
    joblib.dump(svm, 'svm_model_full.pkl')
    joblib.dump(knn, 'knn_model_full.pkl')
    joblib.dump(scaler, 'scaler_full.pkl')
    print("Models saved successfully!")
    print("- svm_model_full.pkl")
    print("- knn_model_full.pkl") 
    print("- scaler_full.pkl")
    
    # Step 7: Summary
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    
    svm_accuracy = np.mean(y_pred_svm == y_test)
    knn_accuracy = np.mean(y_pred_knn == y_test)
    
    print(f"SVM Accuracy on Real Test Data: {svm_accuracy:.4f} ({svm_accuracy*100:.2f}%)")
    print(f"KNN Accuracy on Real Test Data: {knn_accuracy:.4f} ({knn_accuracy*100:.2f}%)")
    
    if knn_accuracy > svm_accuracy:
        print("🏆 KNN performs better on real test data!")
    elif svm_accuracy > knn_accuracy:
        print("🏆 SVM performs better on real test data!")
    else:
        print("🤝 Both models perform equally on real test data!")

if __name__ == "__main__":
    evaluate_on_real_test()
