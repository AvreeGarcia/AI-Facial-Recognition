
import os

from src.data_loader import load_dataset
from src.data_split import split_dataset, save_split_notes
from src.config import DATASET_PATH


# Load dataset
X, y = load_dataset(DATASET_PATH)

print("Full dataset:", X.shape)

# Split dataset
data = split_dataset(X, y)

print("Training images:", data["X_train"].shape)
print("Testing images:", data["X_test"].shape)

print("Known subject test images:",
      len(data["known_test_indices"]))

print("Unseen subject test images:",
      len(data["unseen_test_indices"]))


# Save experiment notes
os.makedirs("results", exist_ok=True)

save_split_notes(
    data,
    y,
    "results/experiment_notes.txt"
)

print("Experiment notes saved!")
