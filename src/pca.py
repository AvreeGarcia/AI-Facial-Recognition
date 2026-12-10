
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from src.config import (
    IMAGE_WIDTH,
    IMAGE_HEIGHT,
    EIGENFACE_COUNT,
    VARIANCE_TARGETS,
    COMPONENT_COUNTS,
    SAMPLE_INDICES
) # To alter the values, check config.py


# do_pca(images)
#
# The basic driver for PCA.
# Analyzes all face images and determines best features
def do_pca(images):
    pca = PCA()
    pca.fit(images)
    return pca


# show_eigenfaces(pca)
# 
# Displays the eigenfaces for the report
def show_eigenfaces(pca):
    _, axes = plt.subplots(2, 5, figsize=(12, 5))
    # plt.subplots() returns both fig and axes. We don't need fig, so we obliterate it.
    # Reduced to _ because I hate seeing warnings.

    for i, ax in enumerate(axes.flat):
        if i < EIGENFACE_COUNT:
            eigenface = pca.components_[i].reshape(IMAGE_HEIGHT, IMAGE_WIDTH)
            ax.imshow(eigenface, cmap="gray")
            ax.set_title(f"Eigenface {i + 1}")

        ax.axis("off")

    plt.tight_layout()
    plt.savefig("results/eigenfaces.png")
    plt.show()

# show_eigenface_importance
#
# Determines how many faces are needed to keep 90%, 95%, and 99% of information
# Displays this for report.
def show_eigenface_importance(pca):
    variance = pca.explained_variance_ratio_
    cumulative = np.cumsum(variance)

    plt.figure(figsize=(10, 5))

    plt.plot(variance, label="Individual importance")
    plt.plot(cumulative, label="Cumulative importance")

    plt.xlabel("Number of Eigenfaces")
    plt.ylabel("Explained Variance")
    plt.title("Eigenface Importance")

    plt.legend()
    plt.grid()

    plt.savefig("results/eigenface_importance.png")
    plt.show()

    for target in VARIANCE_TARGETS:
        count = np.where(cumulative >= target)[0][0] + 1
        print(f"{target * 100:.0f}% variance requires {count} eigenfaces")


# reconstruct_face(pca, image, components)
#
# Uses a certain amount of eigenfaces to rebuild a face.
def reconstruct_face(pca, image, components):
    scores = pca.transform(image.reshape(1, -1))
    reconstruction = pca.mean_ + scores[:, :components] @ pca.components_[:components]
    return reconstruction.reshape(IMAGE_HEIGHT, IMAGE_WIDTH)

# show_reconstructions(pca,images)
#
# Compares the original image to the reconstructions
def show_reconstructions(pca, images):
    _, axes = plt.subplots(len(SAMPLE_INDICES), len(COMPONENT_COUNTS) + 1, figsize=(16, 8))
    # Same thing as before. If there is a work around, PLEASE SOMEONE TELL ME

    for row in range(len(SAMPLE_INDICES)):
        image = images[SAMPLE_INDICES[row]]

        axes[row, 0].imshow(
            image.reshape(IMAGE_HEIGHT, IMAGE_WIDTH),
            cmap="gray"
        )
        axes[row, 0].set_title("Original")
        axes[row, 0].axis("off")

        for col in range(len(COMPONENT_COUNTS)):
            reconstructed = reconstruct_face(
                pca, image, COMPONENT_COUNTS[col]
            )

            axes[row, col + 1].imshow(reconstructed, cmap="gray")
            axes[row, col + 1].set_title(
                f"{COMPONENT_COUNTS[col]} Components"
            )
            axes[row, col + 1].axis("off")

    plt.tight_layout()
    plt.savefig("results/reconstructions.png")
    plt.show()

# measure_reconstruction_error(pca, image)
#
# Uses RMSE to determine the error of the reconstruction
def measure_reconstruction_error(pca, images):
    scores = pca.transform(images)
    errors = []

    for count in COMPONENT_COUNTS:
        reconstructed = pca.mean_ + scores[:, :count] @ pca.components_[:count]

        error = np.sqrt(np.mean((images - reconstructed) ** 2))
        errors.append(error)

    plt.figure(figsize=(10, 5))
    plt.plot(COMPONENT_COUNTS, errors, marker="o")

    plt.xlabel("Number of Eigenfaces")
    plt.ylabel("Reconstruction Error")
    plt.title("Reconstruction Error")

    plt.grid()
    plt.savefig("results/reconstruction_error.png")
    plt.show()

    for i in range(len(COMPONENT_COUNTS)):
        print(f"{COMPONENT_COUNTS[i]} components: RMSE = {errors[i]:.2f}")
