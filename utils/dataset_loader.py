# utils/dataset_loader.py
import cv2
import os
import pandas as pd

def load_data(image_dir, label_csv, target_size=(100, 100)):
    df = pd.read_csv(label_csv)
    images = []
    labels = []

    for index, row in df.iterrows():
        image_path = os.path.join(image_dir, row['filename'])
        if not os.path.exists(image_path):
            continue

        image = cv2.imread(image_path)
        image = cv2.resize(image, target_size)
        label = 1 if row['class'] == 'with_mask' else 0
        images.append(image)
        labels.append(label)

    return images, labels
