
import os
import numpy as np
from PIL import Image

from src.config import (
    DATASET_PATH,
    NON_FACE_PATH,
    IMAGE_WIDTH,
    IMAGE_HEIGHT,
    NUM_SUBJECTS,
    IMAGES_PER_SUBJECT
)


def load_dataset(dataset_path=DATASET_PATH):

    images = []
    labels = []

    for subject in range(1, NUM_SUBJECTS + 1):
        folder = os.path.join(dataset_path, f"s{subject}")
        for image_num in range(1, IMAGES_PER_SUBJECT + 1):

            image_path = os.path.join(folder, f"{image_num}.pgm")
            image = Image.open(image_path).convert("L")
            image_array = np.array(image)

            if image_array.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
                raise ValueError(
                    f"Incorrect image size: {image_path}"
                )

            image_array = image_array.flatten()
            images.append(image_array)
            labels.append(subject)

    X = np.array(images)
    y = np.array(labels)

    print(f"Loaded {len(X)} images")
    print(f"Image dimensions: {IMAGE_HEIGHT} x {IMAGE_WIDTH}")
    print(f"Dataset shape: {X.shape}")

    return X, y

def load_non_faces(non_faces_path=NON_FACE_PATH):
    names = []
    images = []

    for name in os.listdir(non_faces_path):
        image_path = os.path.join(non_faces_path, name)
        image = Image.open(image_path).convert("L")
        image = image.resize((IMAGE_WIDTH, IMAGE_HEIGHT))

        images.append(np.array(image).flatten())
        names.append(name)

    print(f"Loaded {len(images)} non-face images")

    return names, np.array(images)

