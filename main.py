
import os

from src.data_loader import load_dataset
from src.data_split import split_dataset, save_split_notes
from src.config import DATASET_PATH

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

# main()
# 
# Main driver of the program.
# TODO: ADD CLASSIFICATION SECTION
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
    # classification() TODO


if __name__ == "__main__":
    main()