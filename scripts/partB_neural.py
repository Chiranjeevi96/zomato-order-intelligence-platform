"""Part B, Stage 3 - neural-network challenger for the cancellation task (PyTorch).

Run from the project root (after scripts/partB_cancel.py has saved its pipeline):
    python scripts/partB_neural.py

Builds the network task by task (brief Part B, tasks 17 to 21). It uses the same
train/test files and the same fitted preprocessing as Stage 2, converted to dense arrays.
Protocol: the test set is never used to choose anything; it only reports final figures.
"""

from pathlib import Path
import copy
import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
MODELS_DIR = PROJECT_ROOT / "models"
CANCEL_PIPELINE_PATH = MODELS_DIR / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
MLP_PATH = MODELS_DIR / "cancel_mlp.pt"

SEED = 42
TARGET = "cancelled"
HIDDEN_1, HIDDEN_2 = 64, 32
LEARNING_RATE = 1e-3
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
COST_FN = 120   # INR, missed cancellation (same as Stage 2)
COST_FP = 15    # INR, unnecessary confirmation call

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
# Task 19 - training loop and evaluation
# ------------------------------------------------------------

def make_loader(X: np.ndarray, y: np.ndarray) -> DataLoader:
    """Mini-batches of 256 for training, shuffled with a seeded generator so runs repeat."""
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)


def train_one_epoch(model: CancelMLP, loader: DataLoader, loss_fn: nn.Module,
                    optimiser: torch.optim.Optimizer) -> float:
    """One pass over the training data; returns the mean loss per order."""
    model.train()                              # batch norm uses each batch's own statistics
    total, count = 0.0, 0
    for X_batch, y_batch in loader:
        optimiser.zero_grad()                  # 1. zero the gradients from the previous batch
        logits = model(X_batch)                # 2. forward pass
        loss = loss_fn(logits, y_batch)        # 3. loss
        loss.backward()                        # 4. backward pass: compute the gradients
        optimiser.step()                       # 5. optimiser step: update the weights
        total += loss.item() * len(y_batch)
        count += len(y_batch)
    return total / count


def predict_logits(model: CancelMLP, X: np.ndarray) -> np.ndarray:
    """Logits for a whole array, with gradient tracking disabled."""
    model.eval()                               # batch norm uses its stored running statistics
    with torch.no_grad():                      # no gradients needed (faster, less memory)
        return model(torch.from_numpy(X)).numpy()


def task19_training_loop(model: CancelMLP, loss_fn: nn.Module, optimiser: torch.optim.Optimizer,
                         X_fit: np.ndarray, y_fit: np.ndarray,
                         X_val: np.ndarray, y_val: np.ndarray) -> DataLoader:
    """Check the loop with one epoch; task 20 runs the full training."""
    loader = make_loader(X_fit, y_fit)
    before = average_precision_score(y_val, predict_logits(model, X_val))
    loss = train_one_epoch(model, loader, loss_fn, optimiser)
    after = average_precision_score(y_val, predict_logits(model, X_val))

    print("\n=== Task 19: training loop ===")
    print(f"Fit orders {len(y_fit)} | validation orders {len(y_val)} "
          f"(20% of training, stratified, random_state={SEED})")
    print(f"Mini-batches of {BATCH_SIZE}, shuffled: {len(loader)} batches per epoch")
    print("Per batch: zero_grad -> forward -> loss -> backward -> optimiser step")
    print(f"Validation PR-AUC before training: {before:.4f}")
    print(f"After one epoch: training loss {loss:.4f} | validation PR-AUC {after:.4f}")
    return loader

# ------------------------------------------------------------
# Task 20 - scheduler, early stopping and checkpoint
# ------------------------------------------------------------

def task20_train_with_early_stopping(n_features: int, y_fit: np.ndarray, X_fit: np.ndarray,
                                     X_val: np.ndarray, y_val: np.ndarray) -> dict:
    """Full training from a fresh model: ReduceLROnPlateau + early stopping on validation PR-AUC."""
    torch.manual_seed(SEED)                      # fresh, repeatable start (task 19 was only a check)
    model = CancelMLP(n_features)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(y_fit == 0).sum() / (y_fit == 1).sum()]))
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # Halve the learning rate when validation PR-AUC has not improved for 3 epochs.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode="max", factor=0.5, patience=3)
    loader = make_loader(X_fit, y_fit)

    rows, best_pr_auc, best_epoch, best_state, waited = [], -1.0, 0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        lr = optimiser.param_groups[0]["lr"]     # learning rate used in this epoch
        loss = train_one_epoch(model, loader, loss_fn, optimiser)
        val_pr_auc = average_precision_score(y_val, predict_logits(model, X_val))
        scheduler.step(val_pr_auc)
        rows.append({"epoch": epoch, "train_loss": loss, "val_pr_auc": val_pr_auc, "lr": lr})

        if val_pr_auc > best_pr_auc:
            best_pr_auc, best_epoch, waited = val_pr_auc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())   # keep the best weights in memory
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    stopped_early = len(rows) < MAX_EPOCHS

    # Save the best weights, then reload them into a freshly built network.
    model.load_state_dict(best_state)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MLP_PATH)
    reloaded = CancelMLP(n_features)
    reloaded.load_state_dict(torch.load(MLP_PATH, weights_only=True))
    diff = float(np.max(np.abs(predict_logits(model, X_val) - predict_logits(reloaded, X_val))))
    assert diff < 1e-6, "reloaded logits differ"

    table = pd.DataFrame(rows)
    print("\n=== Task 20: scheduler, early stopping and checkpoint ===")
    print(f"ReduceLROnPlateau(mode='max', factor=0.5, patience=3) on validation PR-AUC; "
          f"early stopping patience {PATIENCE}, cap {MAX_EPOCHS} epochs")
    print(table.to_string(index=False, formatters={
        "train_loss": "{:.4f}".format, "val_pr_auc": "{:.4f}".format, "lr": "{:.6f}".format}))
    if stopped_early:
        print(f"Early stopping triggered after epoch {len(rows)}: no improvement for {PATIENCE} epochs")
    else:
        print(f"Reached the {MAX_EPOCHS}-epoch cap without triggering early stopping")
    print(f"Best epoch {best_epoch}: validation PR-AUC {best_pr_auc:.4f}")
    print(f"Saved best weights: models/cancel_mlp.pt ({MLP_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Reloaded into a fresh CancelMLP: max |logit difference| on validation = {diff:.2e} "
          f"(< 1e-6: assertion passed)")
    return {"model": reloaded, "table": table, "best_epoch": best_epoch, "best_pr_auc": best_pr_auc,
            "stopped_after": len(rows)}

# ------------------------------------------------------------
# Task 21 - network versus the best Stage 2 model on the test set
# ------------------------------------------------------------

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def cost_per_1000(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> float:
    """Expected cost in INR per 1,000 orders at one threshold."""
    y_pred = (proba >= threshold).astype(int)
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y_true) * 1000


def test_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    """PR-AUC, recall, precision and cost per 1,000 orders at a fixed threshold."""
    y_pred = (proba >= threshold).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    return {"threshold": threshold,
            "pr_auc": average_precision_score(y_true, proba),
            "recall": tp / int((y_true == 1).sum()),
            "precision": tp / max(int(y_pred.sum()), 1),
            "cost_per_1000": cost_per_1000(y_true, proba, threshold)}


def task21_compare(model: CancelMLP, X_val: np.ndarray, y_val: np.ndarray,
                   X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    """Same Stage 2 threshold rule for both models; the test set is used only here."""
    # Network: threshold chosen on the VALIDATION set by the same cost sweep as Stage 2.
    val_proba = 1 / (1 + np.exp(-predict_logits(model, X_val)))
    val_costs = [cost_per_1000(y_val, val_proba, t) for t in THRESHOLDS]
    nn_threshold = float(THRESHOLDS[int(np.argmin(val_costs))])
    nn_test_proba = 1 / (1 + np.exp(-predict_logits(model, X_test)))

    # Stage 2 model: saved pipeline and its saved threshold (chosen on training OOF probabilities).
    test = pd.read_csv(TEST_PATH, parse_dates=["order_ts"])
    lr_threshold = json.loads(CANCEL_THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"]
    lr_test_proba = joblib.load(CANCEL_PIPELINE_PATH).predict_proba(test)[:, 1]

    table = pd.DataFrame([
        {"model": "Stage 2 logistic regression", **test_metrics(y_test, lr_test_proba, lr_threshold)},
        {"model": "Stage 3 neural network", **test_metrics(y_test, nn_test_proba, nn_threshold)},
    ])

    print("\n=== Task 21: neural network vs best Stage 2 model (test set) ===")
    print(f"Thresholds by the Stage 2 cost rule, never on test: logistic {lr_threshold:.2f} "
          f"(training OOF), network {nn_threshold:.2f} (validation set, lowest cost "
          f"INR {min(val_costs):.2f} per 1,000)")
    print(table.to_string(index=False, formatters={
        "threshold": "{:.2f}".format, "pr_auc": "{:.4f}".format, "recall": "{:.4f}".format,
        "precision": "{:.4f}".format, "cost_per_1000": "{:.2f}".format}))
    return table

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> None:
    X_train, y_train, X_test, y_test = load_data()
    # Validation hold-out (task 19): 20% of the training set, stratified, seed 42.
    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2,
                                                  stratify=y_train, random_state=SEED)
    model = task17_model(X_train.shape[1])
    loss_fn, optimiser = task18_loss_and_optimiser(model, y_fit)
    task19_training_loop(model, loss_fn, optimiser, X_fit, y_fit, X_val, y_val)
    t20 = task20_train_with_early_stopping(X_train.shape[1], y_fit, X_fit, X_val, y_val)
    task21_compare(t20["model"], X_val, y_val, X_test, y_test)

if __name__ == "__main__":
    main()