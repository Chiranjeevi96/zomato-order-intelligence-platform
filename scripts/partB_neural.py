"""Part B, Stage 3 - neural-network challenger for the cancellation task (PyTorch).

Run from the project root (after scripts/partB_cancel.py has saved its pipeline):
    python scripts/partB_neural.py

Builds the network task by task (brief Part B, tasks 17 to 21). It uses the same
train/test files and the same fitted preprocessing as Stage 2, converted to dense arrays.
Protocol: the test set is never used to choose anything; it only reports final figures.
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
MODELS_DIR = PROJECT_ROOT / "models"
CANCEL_PIPELINE_PATH = MODELS_DIR / "cancel_pipeline.joblib"

SEED = 42
TARGET = "cancelled"
HIDDEN_1, HIDDEN_2 = 64, 32
LEARNING_RATE = 1e-3

# Same seed for every random step in PyTorch; one CPU thread so runs repeat exactly.
torch.manual_seed(SEED)
torch.set_num_threads(1)


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train/test features from the Stage 2 fitted preprocessing, as dense float32 arrays."""
    train = pd.read_csv(TRAIN_PATH, parse_dates=["order_ts"])
    test = pd.read_csv(TEST_PATH, parse_dates=["order_ts"])
    # The saved Stage 2 pipeline was fitted on the training set; its 'prep' step is reused as is.
    prep = joblib.load(CANCEL_PIPELINE_PATH).named_steps["prep"]
    X_train = np.asarray(prep.transform(train), dtype=np.float32)
    X_test = np.asarray(prep.transform(test), dtype=np.float32)
    y_train = train[TARGET].to_numpy(dtype=np.float32)
    y_test = test[TARGET].to_numpy(dtype=np.float32)
    return X_train, y_train, X_test, y_test


# ------------------------------------------------------------
# Task 17 - the network (nn.Module)
# ------------------------------------------------------------

class CancelMLP(nn.Module):
    """input -> 64 -> 32 -> 1; batch norm BEFORE ReLU on both hidden layers; output is a raw logit."""

    def __init__(self, n_features: int):
        super().__init__()
        self.hidden1 = nn.Linear(n_features, HIDDEN_1)
        self.bn1 = nn.BatchNorm1d(HIDDEN_1)
        self.hidden2 = nn.Linear(HIDDEN_1, HIDDEN_2)
        self.bn2 = nn.BatchNorm1d(HIDDEN_2)
        self.output = nn.Linear(HIDDEN_2, 1)      # no batch norm and no ReLU on the output
        self.relu = nn.ReLU()
        for layer in (self.hidden1, self.hidden2, self.output):
            # He (Kaiming) initialisation, designed for ReLU networks; biases start at zero.
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.hidden1(x)))
        x = self.relu(self.bn2(self.hidden2(x)))
        return self.output(x).squeeze(1)          # one logit per order


def task17_model(n_features: int) -> CancelMLP:
    """Build the network and count its parameters two ways."""
    model = CancelMLP(n_features)

    by_formula = (
        (n_features * HIDDEN_1 + HIDDEN_1)    # hidden1 weights + biases
        + 2 * HIDDEN_1                        # bn1 scale (gamma) + shift (beta)
        + (HIDDEN_1 * HIDDEN_2 + HIDDEN_2)    # hidden2 weights + biases
        + 2 * HIDDEN_2                        # bn2 scale + shift
        + (HIDDEN_2 * 1 + 1)                  # output weights + bias
    )
    by_pytorch = sum(p.numel() for p in model.parameters())
    assert by_formula == by_pytorch, "parameter counts differ"

    print("\n=== Task 17: network definition ===")
    print(model)
    print(f"Input features (Stage 2 preprocessing): {n_features}")
    print(f"Parameters by formula : ({n_features}x{HIDDEN_1}+{HIDDEN_1}) + 2x{HIDDEN_1} + "
          f"({HIDDEN_1}x{HIDDEN_2}+{HIDDEN_2}) + 2x{HIDDEN_2} + ({HIDDEN_2}x1+1) = {by_formula}")
    print(f"Parameters by PyTorch : sum(p.numel() for p in model.parameters()) = {by_pytorch}")
    print("Both counts equal: assertion passed")
    return model


# ------------------------------------------------------------
# Task 18 - loss and optimiser
# ------------------------------------------------------------

def task18_loss_and_optimiser(model: CancelMLP, y_fit: np.ndarray) -> tuple[nn.Module, torch.optim.Optimizer]:
    """BCEWithLogitsLoss with a positive-class weight (from the 80% fit part), and Adam."""
    negatives, positives = float((y_fit == 0).sum()), float((y_fit == 1).sum())
    pos_weight = torch.tensor([negatives / positives])
    # BCEWithLogitsLoss = sigmoid + binary cross-entropy in one numerically stable step.
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\n=== Task 18: loss and optimiser ===")
    print(f"Loss: BCEWithLogitsLoss(pos_weight = negatives / positives = "
          f"{int(negatives)} / {int(positives)} = {pos_weight.item():.4f})")
    print(f"Optimiser: Adam, learning rate {LEARNING_RATE}")
    return loss_fn, optimiser


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> None:
    X_train, y_train, X_test, y_test = load_data()
    # Validation hold-out (task 19): 20% of the training set, stratified, seed 42.
    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2,
                                                  stratify=y_train, random_state=SEED)
    model = task17_model(X_train.shape[1])
    task18_loss_and_optimiser(model, y_fit)


if __name__ == "__main__":
    main()