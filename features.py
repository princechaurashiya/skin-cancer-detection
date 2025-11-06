import cv2
import numpy as np

def extract_raw_pixels(img):
    """Image ko flatten karke raw pixel vector return karta hai."""
    return img.flatten()

def extract_color_histogram(img, bins=(8, 8, 8)):
    """Color histogram features (RGB channels)."""
    hist = cv2.calcHist([img], [0, 1, 2], None, bins, [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()

def extract_features(images, method="raw"):
    """
    Feature extraction choose karne ke liye.
    method = "raw" ya "hist"
    """
    features = []
    for img in images:
        if method == "raw":
            feat = extract_raw_pixels(img)
        elif method == "hist":
            feat = extract_color_histogram(img)
        else:
            raise ValueError("Unknown method")
        features.append(feat)
    return np.array(features)
