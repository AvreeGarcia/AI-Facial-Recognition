
import numpy as np
from src.config import RANDOM_SEED, IMAGES_PER_SUBJECT


def split_dataset(X, y):

    rng = np.random.default_rng(RANDOM_SEED)

    train_indices = []
    known_test_indices = []
    unseen_test_indices = []

    # First 35 subjects
    for subject in range(1, 36):

        indices = np.where(y == subject)[0]

        # Randomly select 8 images for training
        train = rng.choice(indices, 8, replace=False)

        # Remaining 2 images for testing
        test = np.setdiff1d(indices, train)

        train_indices.extend(train)
        known_test_indices.extend(test)

    # Last 5 subjects: all images used for testing
    for subject in range(36, 41):

        indices = np.where(y == subject)[0]

        unseen_test_indices.extend(indices)

    # Combine testing groups
    test_indices = known_test_indices + unseen_test_indices

    return {
        "X_train": X[train_indices],
        "y_train": y[train_indices],

        "X_test": X[test_indices],
        "y_test": y[test_indices],

        "train_indices": train_indices,
        "known_test_indices": known_test_indices,
        "unseen_test_indices": unseen_test_indices,

        "test_indices": test_indices
    }


def save_split_notes(data, y, output_path):

    with open(output_path, "w") as file:

        file.write("AI FINAL PROJECT - DATASET SPLIT\n")
        file.write("================================\n\n")

        file.write(f"Random seed: {RANDOM_SEED}\n")
        file.write(f"Total images: {len(y)}\n")
        file.write(f"Total subjects: {len(np.unique(y))}\n\n")

        file.write("TRAINING SET\n")
        file.write("------------\n")
        file.write(f"Total images: {len(data['train_indices'])}\n")
        file.write("Subjects: 1-35\n")
        file.write("Images per subject: 8\n\n")

        file.write("KNOWN SUBJECT TEST SET\n")
        file.write("----------------------\n")
        file.write(
            f"Total images: {len(data['known_test_indices'])}\n"
        )
        file.write("Subjects: 1-35\n")
        file.write("Images per subject: 2\n\n")

        file.write("UNSEEN SUBJECT TEST SET\n")
        file.write("----------------------\n")
        file.write(
            f"Total images: {len(data['unseen_test_indices'])}\n"
        )
        file.write("Subjects: 36-40\n")
        file.write("Images per subject: 10\n\n")

        file.write("SELECTED TRAINING IMAGES\n")
        file.write("------------------------\n")

        for index in data["train_indices"]:

            subject = y[index]
            image_num = index % IMAGES_PER_SUBJECT + 1

            file.write(
                f"Subject {subject}: Image {image_num}\n"
            )

        file.write("\nSELECTED TEST IMAGES\n")
        file.write("--------------------\n")

        for index in data["test_indices"]:

            subject = y[index]
            image_num = index % IMAGES_PER_SUBJECT + 1

            file.write(
                f"Subject {subject}: Image {image_num}\n"
            )

        file.write("\nEND OF SPLIT NOTES\n")
