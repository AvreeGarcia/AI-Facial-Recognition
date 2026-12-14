
import os
import numpy as np

from src.data_loader import load_dataset, load_non_faces
from src.data_split import split_dataset, save_split_notes
from src.config import DATASET_PATH

from src.classification import (
    face_recognition_error_histogram,
    normalize,
    project,
    pca_error,
    identify,
    face_threshold,
    test_faces,
    test_non_faces,
    test_identification,
    show_non_faces,
    show_wrong_identification
)

from src.pca import (
    do_pca,
    show_eigenfaces,
    show_eigenface_importance,
    show_reconstructions,
    measure_reconstruction_error
)

# dim_red(X, pca)
#
# Utilizes Dimenionality Reduction to
# reconstruct facial images, and determine
# importance of features and margin of error
def dim_red(X, pca):
    print("\nDisplaying eigenfaces...")
    show_eigenfaces(pca)
    
    print("\nMeasuring eigenface importance...")
    show_eigenface_importance(pca)

    print("\nReconstructing faces...")
    show_reconstructions(pca, X)

    print("\nMeasuring reconstruction error...")
    measure_reconstruction_error(pca, X)


def face_recognition(A_train, data, pca):
    print("\nComputing face threshold...")
    threshold = face_threshold(A_train, data["y_train"])
    print(f"Face threshold: {threshold:.3f}")

    print("\nTesting face recognition...")
    face_errors = test_faces(data, pca, threshold)

    print("\nTesting non-face recognition...")
    non_face_errors = test_non_faces(pca, threshold)
    
    face_recognition_error_histogram(face_errors, non_face_errors, threshold)
    show_non_faces(non_face_errors, threshold)

def face_identification(A_train, data, pca):
    print("\nTesting face identification...")
    test_identification(A_train, data, pca)
    show_wrong_identification(A_train, data, pca)
    
# main()
# 
# Main driver of the program.
def main():
    os.makedirs("results", exist_ok=True)

    X, y = load_dataset(DATASET_PATH)

    print("\nPerforming PCA...")
    pca = do_pca(X)

    data = split_dataset(X, y)
    print("Training images:", data["X_train"].shape)
    print("Testing images:", data["X_test"].shape)

    print("Known subject test images:", len(data["known_test_indices"]))
    print("Unseen subject test images:", len(data["unseen_test_indices"]))

    save_split_notes(data, y, "results/experiment_notes.txt")
    print("\nExperiment notes saved!")

    save_split_notes(data, y, "results/experiment_notes.txt")

    dim_red(X, pca)
    
    # classification() 
    A_train = normalize(data["X_train"])
    train_pca = do_pca(A_train)

    face_recognition(A_train, data, train_pca)
    face_identification(A_train, data, train_pca)

if __name__ == "__main__":
    main()