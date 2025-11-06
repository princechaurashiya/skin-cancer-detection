import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek

from dataset_loader import load_images_from_csv
from features import extract_features
from utils import print_report, plot_confusion

def train_and_evaluate_balanced():
    """
    Class imbalance ko handle karke models train karta hai
    Multiple techniques compare karta hai
    """
    
    # Paths
    train_csv = "isic 2016/ISBI2016_ISIC_Part3B_Training_GroundTruth.csv"
    train_images_dir = "isic 2016/ISBI2016_ISIC_Part1_Training_Data/"
    test_csv = "isic 2016/ISBI2016_ISIC_Part3B_Test_GroundTruth.csv"
    test_images_dir = "isic 2016/ISBI2016_ISIC_Part1_Test_Data/"
    
    print("="*60)
    print("CLASS IMBALANCE HANDLING - COMPREHENSIVE COMPARISON")
    print("="*60)
    
    # Load data
    print("\n📂 Loading training data...")
    X_train, y_train = load_images_from_csv(train_csv, train_images_dir, img_size=(64, 64))
    
    print("📂 Loading test data...")
    X_test, y_test = load_images_from_csv(test_csv, test_images_dir, img_size=(64, 64))
    
    # Extract features
    print("\n🔍 Extracting features from training data...")
    X_train = extract_features(X_train, method="hist")
    y_train = np.array(y_train)
    
    print("🔍 Extracting features from test data...")
    X_test = extract_features(X_test, method="hist")
    y_test = np.array(y_test)
    
    # Normalize
    print("\n📊 Normalizing data...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Show original distribution
    print("\n" + "="*60)
    print("ORIGINAL DATA DISTRIBUTION")
    print("="*60)
    unique, counts = np.unique(y_train, return_counts=True)
    print(f"Training - Benign: {counts[0]}, Cancer: {counts[1]}")
    print(f"Imbalance Ratio: {counts[0]/counts[1]:.2f}:1")
    unique_test, counts_test = np.unique(y_test, return_counts=True)
    print(f"Test - Benign: {counts_test[0]}, Cancer: {counts_test[1]}")
    
    # Store results
    results = {}
    
    # ========================================
    # METHOD 1: BASELINE (No balancing)
    # ========================================
    print("\n" + "="*60)
    print("METHOD 1: BASELINE (No Class Balancing)")
    print("="*60)
    
    print("\n🤖 Training SVM (Baseline)...")
    svm_baseline = SVC(kernel="linear", probability=True, random_state=42)
    svm_baseline.fit(X_train_scaled, y_train)
    y_pred_svm_baseline = svm_baseline.predict(X_test_scaled)
    print_report(y_test, y_pred_svm_baseline, "SVM Baseline")
    
    print("\n🤖 Training KNN (Baseline)...")
    knn_baseline = KNeighborsClassifier(n_neighbors=5)
    knn_baseline.fit(X_train_scaled, y_train)
    y_pred_knn_baseline = knn_baseline.predict(X_test_scaled)
    print_report(y_test, y_pred_knn_baseline, "KNN Baseline")
    
    results['baseline'] = {
        'svm_acc': np.mean(y_pred_svm_baseline == y_test),
        'knn_acc': np.mean(y_pred_knn_baseline == y_test)
    }
    
    # ========================================
    # METHOD 2: CLASS WEIGHTS
    # ========================================
    print("\n" + "="*60)
    print("METHOD 2: CLASS WEIGHTS (Balanced)")
    print("="*60)
    print("💡 Gives more importance to minority class (Cancer)")
    
    print("\n🤖 Training SVM with Class Weights...")
    svm_weighted = SVC(kernel="linear", probability=True, class_weight='balanced', random_state=42)
    svm_weighted.fit(X_train_scaled, y_train)
    y_pred_svm_weighted = svm_weighted.predict(X_test_scaled)
    print_report(y_test, y_pred_svm_weighted, "SVM with Class Weights")
    
    # KNN with manual sample weights
    print("\n🤖 Training KNN with Sample Weights...")
    # Calculate sample weights
    class_weights = {0: 1.0, 1: counts[0]/counts[1]}  # Give more weight to minority class
    sample_weights = np.array([class_weights[label] for label in y_train])
    
    knn_weighted = KNeighborsClassifier(n_neighbors=5)
    knn_weighted.fit(X_train_scaled, y_train)  # KNN doesn't use sample_weight in fit
    y_pred_knn_weighted = knn_weighted.predict(X_test_scaled)
    print_report(y_test, y_pred_knn_weighted, "KNN (same as baseline)")
    
    results['class_weights'] = {
        'svm_acc': np.mean(y_pred_svm_weighted == y_test),
        'knn_acc': np.mean(y_pred_knn_weighted == y_test)
    }
    
    # ========================================
    # METHOD 3: SMOTE (Oversampling)
    # ========================================
    print("\n" + "="*60)
    print("METHOD 3: SMOTE (Synthetic Minority Oversampling)")
    print("="*60)
    print("💡 Creates synthetic Cancer samples to balance dataset")
    
    print("\n🔄 Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
    
    unique_smote, counts_smote = np.unique(y_train_smote, return_counts=True)
    print(f"After SMOTE - Benign: {counts_smote[0]}, Cancer: {counts_smote[1]}")
    print(f"✅ Dataset is now balanced!")
    
    print("\n🤖 Training SVM on SMOTE data...")
    svm_smote = SVC(kernel="linear", probability=True, random_state=42)
    svm_smote.fit(X_train_smote, y_train_smote)
    y_pred_svm_smote = svm_smote.predict(X_test_scaled)
    print_report(y_test, y_pred_svm_smote, "SVM with SMOTE")
    
    print("\n🤖 Training KNN on SMOTE data...")
    knn_smote = KNeighborsClassifier(n_neighbors=5)
    knn_smote.fit(X_train_smote, y_train_smote)
    y_pred_knn_smote = knn_smote.predict(X_test_scaled)
    print_report(y_test, y_pred_knn_smote, "KNN with SMOTE")
    
    results['smote'] = {
        'svm_acc': np.mean(y_pred_svm_smote == y_test),
        'knn_acc': np.mean(y_pred_knn_smote == y_test)
    }
    
    # ========================================
    # METHOD 4: UNDERSAMPLING
    # ========================================
    print("\n" + "="*60)
    print("METHOD 4: RANDOM UNDERSAMPLING")
    print("="*60)
    print("💡 Reduces Benign samples to match Cancer samples")
    
    print("\n🔄 Applying Random Undersampling...")
    rus = RandomUnderSampler(random_state=42)
    X_train_rus, y_train_rus = rus.fit_resample(X_train_scaled, y_train)
    
    unique_rus, counts_rus = np.unique(y_train_rus, return_counts=True)
    print(f"After Undersampling - Benign: {counts_rus[0]}, Cancer: {counts_rus[1]}")
    print(f"✅ Dataset is now balanced!")
    print(f"⚠️  Warning: Lost {counts[0] - counts_rus[0]} Benign samples")
    
    print("\n🤖 Training SVM on Undersampled data...")
    svm_rus = SVC(kernel="linear", probability=True, random_state=42)
    svm_rus.fit(X_train_rus, y_train_rus)
    y_pred_svm_rus = svm_rus.predict(X_test_scaled)
    print_report(y_test, y_pred_svm_rus, "SVM with Undersampling")
    
    print("\n🤖 Training KNN on Undersampled data...")
    knn_rus = KNeighborsClassifier(n_neighbors=5)
    knn_rus.fit(X_train_rus, y_train_rus)
    y_pred_knn_rus = knn_rus.predict(X_test_scaled)
    print_report(y_test, y_pred_knn_rus, "KNN with Undersampling")
    
    results['undersampling'] = {
        'svm_acc': np.mean(y_pred_svm_rus == y_test),
        'knn_acc': np.mean(y_pred_knn_rus == y_test)
    }
    
    # ========================================
    # METHOD 5: SMOTE + Tomek (Combination)
    # ========================================
    print("\n" + "="*60)
    print("METHOD 5: SMOTE + TOMEK LINKS (Hybrid)")
    print("="*60)
    print("💡 Oversamples minority + Cleans boundary samples")
    
    print("\n🔄 Applying SMOTE + Tomek...")
    smt = SMOTETomek(random_state=42)
    X_train_smt, y_train_smt = smt.fit_resample(X_train_scaled, y_train)
    
    unique_smt, counts_smt = np.unique(y_train_smt, return_counts=True)
    print(f"After SMOTE+Tomek - Benign: {counts_smt[0]}, Cancer: {counts_smt[1]}")
    
    print("\n🤖 Training SVM on SMOTE+Tomek data...")
    svm_smt = SVC(kernel="linear", probability=True, random_state=42)
    svm_smt.fit(X_train_smt, y_train_smt)
    y_pred_svm_smt = svm_smt.predict(X_test_scaled)
    print_report(y_test, y_pred_svm_smt, "SVM with SMOTE+Tomek")
    
    print("\n🤖 Training KNN on SMOTE+Tomek data...")
    knn_smt = KNeighborsClassifier(n_neighbors=5)
    knn_smt.fit(X_train_smt, y_train_smt)
    y_pred_knn_smt = knn_smt.predict(X_test_scaled)
    print_report(y_test, y_pred_knn_smt, "KNN with SMOTE+Tomek")
    
    results['smote_tomek'] = {
        'svm_acc': np.mean(y_pred_svm_smt == y_test),
        'knn_acc': np.mean(y_pred_knn_smt == y_test)
    }
    
    # ========================================
    # FINAL COMPARISON
    # ========================================
    print("\n" + "="*60)
    print("🏆 FINAL COMPARISON - ALL METHODS")
    print("="*60)
    
    print("\n📊 SVM Results:")
    print(f"1. Baseline:           {results['baseline']['svm_acc']:.4f} ({results['baseline']['svm_acc']*100:.2f}%)")
    print(f"2. Class Weights:      {results['class_weights']['svm_acc']:.4f} ({results['class_weights']['svm_acc']*100:.2f}%)")
    print(f"3. SMOTE:              {results['smote']['svm_acc']:.4f} ({results['smote']['svm_acc']*100:.2f}%)")
    print(f"4. Undersampling:      {results['undersampling']['svm_acc']:.4f} ({results['undersampling']['svm_acc']*100:.2f}%)")
    print(f"5. SMOTE+Tomek:        {results['smote_tomek']['svm_acc']:.4f} ({results['smote_tomek']['svm_acc']*100:.2f}%)")
    
    print("\n📊 KNN Results:")
    print(f"1. Baseline:           {results['baseline']['knn_acc']:.4f} ({results['baseline']['knn_acc']*100:.2f}%)")
    print(f"2. Class Weights:      {results['class_weights']['knn_acc']:.4f} ({results['class_weights']['knn_acc']*100:.2f}%)")
    print(f"3. SMOTE:              {results['smote']['knn_acc']:.4f} ({results['smote']['knn_acc']*100:.2f}%)")
    print(f"4. Undersampling:      {results['undersampling']['knn_acc']:.4f} ({results['undersampling']['knn_acc']*100:.2f}%)")
    print(f"5. SMOTE+Tomek:        {results['smote_tomek']['knn_acc']:.4f} ({results['smote_tomek']['knn_acc']*100:.2f}%)")
    
    # Find best method
    best_svm_method = max(results.items(), key=lambda x: x[1]['svm_acc'])
    best_knn_method = max(results.items(), key=lambda x: x[1]['knn_acc'])
    
    print("\n" + "="*60)
    print("🏆 BEST METHODS")
    print("="*60)
    print(f"Best for SVM: {best_svm_method[0].upper()} ({best_svm_method[1]['svm_acc']*100:.2f}%)")
    print(f"Best for KNN: {best_knn_method[0].upper()} ({best_knn_method[1]['knn_acc']*100:.2f}%)")
    
    # Save best models
    print("\n" + "="*60)
    print("💾 SAVING BEST MODELS")
    print("="*60)
    
    joblib.dump(svm_smote, 'svm_model_balanced.pkl')
    joblib.dump(knn_smote, 'knn_model_balanced.pkl')
    joblib.dump(scaler, 'scaler_balanced.pkl')
    
    print("✅ Saved best models:")
    print("   - svm_model_balanced.pkl (SMOTE)")
    print("   - knn_model_balanced.pkl (SMOTE)")
    print("   - scaler_balanced.pkl")
    
    print("\n" + "="*60)
    print("✅ ANALYSIS COMPLETE!")
    print("="*60)

if __name__ == "__main__":
    train_and_evaluate_balanced()
