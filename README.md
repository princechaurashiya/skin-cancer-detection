# 🩺 Skin Cancer Detection using Machine Learning

A machine learning project that classifies skin lesion images as **Benign (Non-Cancer)** or **Malignant (Cancer)** using traditional ML algorithms.

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [How It Works](#-how-it-works)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results](#-results)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)

---

## 🎯 Project Overview

This project uses **Support Vector Machine (SVM)** and **K-Nearest Neighbors (KNN)** algorithms to detect skin cancer from dermoscopic images. The system:

- ✅ Loads and preprocesses skin lesion images
- ✅ Extracts color histogram features
- ✅ Trains two ML models (SVM & KNN)
- ✅ Evaluates performance on test data
- ✅ Provides binary classification (Benign vs Malignant)

**Goal:** Help in early detection of skin cancer through automated image analysis.

---

## 📊 Dataset

**Source:** ISIC 2016 Challenge Dataset (International Skin Imaging Collaboration)

### Dataset Statistics:
- **Training Images:** 900 images
- **Test Images:** 379 images
- **Image Format:** JPG (dermoscopic images)
- **Classes:** 
  - `0` = Benign (Non-Cancer)
  - `1` = Malignant (Cancer)

### Dataset Structure:
```
isic 2016/
├── ISBI2016_ISIC_Part1_Training_Data/       # 900 training images
├── ISBI2016_ISIC_Part3B_Training_GroundTruth.csv  # Training labels
├── ISBI2016_ISIC_Part1_Test_Data/           # 379 test images
└── ISBI2016_ISIC_Part3B_Test_GroundTruth.csv      # Test labels
```

---

## 📁 Project Structure

```
ML/
├── isic 2016/                    # Dataset folder
│   ├── Training images
│   ├── Training labels (CSV)
│   ├── Test images
│   └── Test labels (CSV)
│
├── dataset_loader.py             # Loads images and labels from CSV
├── features.py                   # Feature extraction (raw pixels & histogram)
├── utils.py                      # Utility functions (metrics, plots)
├── train_knn_svm.py             # Development training (80-20 split)
├── evaluate_on_test.py          # Final evaluation on test set
└── README.md                     # Project documentation
```

---

## 🔄 How It Works

### 1. **Data Loading** (`dataset_loader.py`)
- Reads CSV files containing image names and labels
- Loads corresponding images from directories
- Resizes images to 64x64 pixels
- Converts labels: `benign` → 0, `malignant` → 1

### 2. **Feature Extraction** (`features.py`)
Two methods available:
- **Raw Pixels:** Flattens image into pixel vector (12,288 features)
- **Color Histogram:** RGB histogram features (768 features) ✅ **Used by default**

### 3. **Preprocessing**
- Normalizes pixel values (0-1 range)
- Standardizes features using `StandardScaler`
- Ensures consistent data distribution

### 4. **Model Training**
Two machine learning models:

#### **SVM (Support Vector Machine)**
- Kernel: Linear
- Probability estimates: Enabled
- Good for binary classification

#### **KNN (K-Nearest Neighbors)**
- Number of neighbors: 5
- Distance-based classification
- Simple yet effective

### 5. **Evaluation**
- Classification metrics: Precision, Recall, F1-Score
- Confusion matrix visualization
- Accuracy comparison between models

---

## 🛠️ Installation

### Prerequisites
- Python 3.7+
- pip (Python package manager)

### Install Required Packages

```bash
pip install numpy opencv-python pandas scikit-learn matplotlib seaborn joblib
```

Or install from requirements file:

```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### **Option 1: Quick Development Testing**

Train models with 80-20 train-validation split:

```bash
python3 train_knn_svm.py
```

**What it does:**
- Splits training data (80% train, 20% validation)
- Trains SVM and KNN models
- Shows validation results
- Saves models as `.pkl` files

**Output:**
```
Loading training data...
Extracting features...

===== SVM Results =====
              precision    recall  f1-score   support
           0       0.84      0.87      0.85       148
           1       0.27      0.22      0.24        32
    accuracy                           0.76       180

===== KNN Results =====
              precision    recall  f1-score   support
           0       0.84      0.94      0.89       148
           1       0.40      0.19      0.26        32
    accuracy                           0.81       180
```

---

### **Option 2: Final Evaluation on Test Set**

Train on full training data and evaluate on separate test set:

```bash
python3 evaluate_on_test.py
```

**What it does:**
- Trains models on **100% training data** (900 images)
- Evaluates on **separate test set** (379 images)
- Saves trained models for future use
- Shows comprehensive results

**Saved Models:**
- `svm_model_full.pkl` - Trained SVM model
- `knn_model_full.pkl` - Trained KNN model
- `scaler_full.pkl` - Feature scaler

---

## 📈 Results

### Performance Metrics (Validation Set)

| Model | Accuracy | Precision (Cancer) | Recall (Cancer) | F1-Score (Cancer) |
|-------|----------|-------------------|-----------------|-------------------|
| **SVM** | 76% | 0.27 | 0.22 | 0.24 |
| **KNN** | 81% | 0.40 | 0.19 | 0.26 |

### Key Observations:

✅ **KNN performs better** overall (81% accuracy)  
⚠️ **Class imbalance issue:** Both models struggle with cancer detection (minority class)  
📊 **High precision for benign cases:** ~84% for both models  
🔴 **Low recall for cancer cases:** Models miss many cancer cases  

### Confusion Matrix Visualization

Both models generate confusion matrices showing:
- True Positives (TP): Correctly identified cancer cases
- True Negatives (TN): Correctly identified benign cases
- False Positives (FP): Benign cases misclassified as cancer
- False Negatives (FN): Cancer cases misclassified as benign

---

## 💻 Technologies Used

### Programming Language
- **Python 3.x**

### Libraries & Frameworks
- **NumPy** - Numerical computations
- **OpenCV (cv2)** - Image processing
- **Pandas** - Data manipulation
- **Scikit-learn** - Machine learning algorithms
- **Matplotlib** - Data visualization
- **Seaborn** - Statistical plots
- **Joblib** - Model serialization

### Machine Learning Algorithms
- **Support Vector Machine (SVM)** - Linear kernel
- **K-Nearest Neighbors (KNN)** - k=5

### Feature Engineering
- **Color Histogram** - RGB channel histograms (8x8x8 bins)
- **StandardScaler** - Feature normalization

---

## 🔮 Future Improvements

### 1. **Handle Class Imbalance**
- Use SMOTE (Synthetic Minority Over-sampling)
- Apply class weights in models
- Collect more cancer samples

### 2. **Advanced Features**
- Texture features (GLCM, LBP)
- Shape features (asymmetry, border irregularity)
- Deep learning features (CNN embeddings)

### 3. **Better Models**
- Deep Learning (CNN, ResNet, EfficientNet)
- Ensemble methods (Random Forest, XGBoost)
- Transfer learning from pre-trained models

### 4. **Hyperparameter Tuning**
- Grid Search / Random Search
- Cross-validation
- Optimize SVM kernel and KNN neighbors

### 5. **Deployment**
- Web application (Flask/Django)
- Mobile app integration
- Real-time prediction API

### 6. **Data Augmentation**
- Rotation, flipping, scaling
- Color jittering
- Increase training data diversity

---

## ⚠️ Important Disclaimer

**This project is for educational and research purposes only.**

- ❌ **NOT a substitute for professional medical diagnosis**
- ❌ **NOT approved for clinical use**
- ✅ **Always consult a qualified dermatologist** for skin lesion evaluation
- ✅ **Early detection saves lives** - see a doctor if concerned

---

## 📝 How to Run the Complete Pipeline

```bash
# Step 1: Quick validation test
python3 train_knn_svm.py

# Step 2: Full training and evaluation
python3 evaluate_on_test.py
```

---

## 📊 Model Workflow Diagram

```
Input Image (Skin Lesion)
        ↓
Preprocessing (Resize to 64x64, Normalize)
        ↓
Feature Extraction (Color Histogram - 768 features)
        ↓
Normalization (StandardScaler)
        ↓
Model Training (SVM + KNN)
        ↓
Prediction (Benign / Malignant)
        ↓
Evaluation (Accuracy, Precision, Recall, F1)
```

---

## 🎓 Learning Outcomes

This project demonstrates:
- ✅ Image preprocessing and feature extraction
- ✅ Binary classification with traditional ML
- ✅ Model evaluation and comparison
- ✅ Handling medical imaging data
- ✅ Real-world ML pipeline implementation

---

## 📧 Contact & Support

For questions or improvements, feel free to:
- Open an issue
- Submit a pull request
- Contact the project maintainer

---

## 📜 License

This project uses the ISIC 2016 dataset, which is publicly available for research purposes.

---

## 🙏 Acknowledgments

- **ISIC (International Skin Imaging Collaboration)** for providing the dataset
- **Scikit-learn** community for excellent ML tools
- **OpenCV** for image processing capabilities

---

**Made with ❤️ for early skin cancer detection research**
