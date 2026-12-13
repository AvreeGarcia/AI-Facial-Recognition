import numpy as np

from src.data_loader import load_non_faces
from src.pca import do_pca

K= 50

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

    return max(errors) * 1.05

def test_faces(data, pca, threshold):
    A_test = normalize(data["X_test"])
    detected = np.mean(pca_error(A_test, pca) < threshold)
    print(f"Detected faces: {detected:.1%}")

def test_non_faces(pca, threshold):
    names, non_faces = load_non_faces()

    for name, error in zip(names, pca_error(normalize(non_faces), pca)):
        print((name, "is a face" if error < threshold else "is not a face"))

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