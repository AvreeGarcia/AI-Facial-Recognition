import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_non_faces
from src.pca import do_pca

K = 100 # Eigenface value for classification

def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def residual(y, A):
    beta = np.linalg.pinv(A) @ y
    return np.linalg.norm(y - A @ beta)

def project(x, pca):
    return (x - pca.mean_) @ pca.components_[:K].T

def pca_error(x, pca):
    rebuilt = pca.mean_ + project(x, pca) @ pca.components_[:K]
    return np.linalg.norm(x - rebuilt, axis=1)

def identify(z, z_train, y_train, people):
    errors = [residual(z, z_train[y_train == person].T) for person in people]
    return people[np.argmin(errors)]

def face_threshold(A_train, y_train):
    errors = [] 
    for person in np.unique(y_train):
        pca_without_person = do_pca(A_train[y_train != person])
        errors.extend(pca_error(A_train[y_train == person], pca_without_person))

    return max(errors)

def test_faces(data, pca, threshold):
    A_test = normalize(data["X_test"])
    errors = pca_error(A_test, pca) 
    detected = np.mean(errors < threshold)
    print(f"Detected faces: {detected:.1%}")
    
    return errors

def test_non_faces(pca, threshold):
    names, non_faces = load_non_faces()

    errors = pca_error(normalize(non_faces), pca)
    for name, error in zip(names, errors):
        print((name, "is a face" if error < threshold else "is not a face"))
    
    return errors

def face_recognition_error_histogram(face_errors, non_face_errors, threshold):
    all_errors = np.concatenate([face_errors, non_face_errors])
    bins = np.linspace(min(all_errors), max(all_errors), 30)
    
    plt.hist(face_errors, bins=bins, alpha=0.5, label="Test Faces")
    plt.hist(non_face_errors, bins=bins, alpha=0.5, label="Test Non-Faces")
    plt.axvline(threshold, color='black', linestyle='dashed', linewidth=1, label='Threshold')
    plt.xlabel("Reconstruction Error")
    plt.ylabel("Number of Images")
    plt.title("Face vs Non-Face Reconstruction Errors")
    plt.legend()
    plt.show()

def show_non_faces(errors, threshold):
    names, images = load_non_faces()

    for index in range(6):
        result = "is a face" if errors[index] < threshold else "is not a face"
        plt.subplot(2, 3, index + 1)
        plt.imshow(images[index].reshape(112, 92), cmap='gray')
        plt.title(f"{names[index]}\n{result} ({errors[index]:.3f})")
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def test_identification(A_train, data, pca):
    y_train = data["y_train"]
    y_test = data["y_test"]
    people = np.unique(y_train)
    known = np.isin(y_test, people)

    z_train = project(A_train, pca)
    z_test = project(normalize(data["X_test"][known]), pca)

    predictions = np.array([identify(z, z_train, y_train, people) for z in z_test])
    accuracy = np.mean(predictions == y_test[known])
    print(f"Identification accuracy: {accuracy:.1%}")

def show_wrong_identification(A_train, data, pca):
    y_train = data["y_train"]
    y_test = data["y_test"]
    X_train = data["X_train"]
    people = np.unique(y_train)
    known = np.isin(y_test, people)
    z_train = project(A_train, pca)
    wrong = []

    for image, actual in zip(data["X_test"][known], y_test[known]):
        z  = project(normalize(image.reshape(1, -1)), pca)[0]
        predicted = identify(z, z_train, y_train, people)
        if predicted != actual:
            wrong.append((image, actual, predicted))

    for row, (image, actual, predicted) in enumerate(wrong[:6]):
        pictures = [(image, f"Test image: {actual}"), 
                   (X_train[y_train == actual][0], f"Train image: {actual}"), 
                   (X_train[y_train == predicted][0], f"Train image: {predicted}")
        ]

        for col, (picture, title) in enumerate(pictures):
            plt.subplot(2, 3, row * 3 + col + 1)
            plt.imshow(picture.reshape(112, 92), cmap='gray')
            plt.title(title)
            plt.axis('off')

    plt.tight_layout()
    plt.show()