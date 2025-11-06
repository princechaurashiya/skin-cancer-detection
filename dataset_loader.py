import os
import cv2
import pandas as pd

def load_images_from_csv(csv_path, images_dir, img_size=(64, 64)):
    """
    CSV padhta hai aur uske hisaab se images + labels load karta hai.
    Handles both text labels ('benign'/'malignant') and numeric labels (0.0/1.0)
    """
    df = pd.read_csv(csv_path, header=None, names=['image', 'label'])
    X, y = [], []

    for _, row in df.iterrows():
        img_name = row['image']
        label_value = row['label']

        # Convert labels to binary (0 = benign, 1 = malignant)
        if isinstance(label_value, str):
            # Text labels: 'benign' or 'malignant'
            label = 1 if label_value == 'malignant' else 0
        else:
            # Numeric labels: 0.0 or 1.0
            label = int(label_value)

        img_path = os.path.join(images_dir, f"{img_name}.jpg")
        if os.path.exists(img_path):
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
            img = cv2.resize(img, img_size)
            X.append(img)
            y.append(label)

    return X, y
