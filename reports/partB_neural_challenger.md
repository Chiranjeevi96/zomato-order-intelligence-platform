# Part B Stage 3 - Neural-network challenger

Script: `scripts/partB_neural.py` (run from the project root after `scripts/partB_cancel.py`:
`python scripts/partB_neural.py`).

The network uses the same train and test files and the same fitted preprocessing as Stage 2: the
`prep` step of `models/cancel_pipeline.joblib` (fitted on the training set) is loaded and applied
unchanged, and its output is converted to dense float32 arrays (29 features). Validation hold-out:
20% of the training set, stratified on `cancelled`, `random_state=42` (7,654 fit / 1,914 validation
orders). The test set is only used for the final comparison.

## 1. Network definition

`CancelMLP` subclasses `nn.Module`: input (29) -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 ->
BatchNorm -> ReLU -> Linear 1. Batch normalisation comes before the ReLU on both hidden layers; the
output layer has no batch normalisation and no ReLU, so it returns a raw logit. All three linear
layers use He (Kaiming) initialisation for ReLU, with biases set to zero.

| Layer | Weights | Biases or BN scale/shift | Parameters |
| --- | ---: | ---: | ---: |
| Linear 29 -> 64 | 1,856 | 64 | 1,920 |
| BatchNorm 64 | - | 128 | 128 |
| Linear 64 -> 32 | 2,048 | 32 | 2,080 |
| BatchNorm 32 | - | 64 | 64 |
| Linear 32 -> 1 | 32 | 1 | 33 |
| **Total** | | | **4,225** |

Parameter count by formula: 4,225; by `sum(p.numel() for p in model.parameters())`: 4,225. An
`assert` in the script confirms they are equal.

The network has 4,225 parameters to learn, against 30 for the Stage 2 logistic regression (29 weights and an intercept). With so many more parameters it can fit more complex patterns but can also memorise the training data, so training needs a validation set and early stopping.

## 2. Loss and optimiser

Loss: `BCEWithLogitsLoss(pos_weight=14.2774)`, where pos_weight = completed / cancelled orders in the
80% fit part = 7,153 / 501. It combines the sigmoid and binary cross-entropy in one numerically stable
step, and the weight makes each cancellation count about 14 times as much as a completed order,
the same idea as `scale_pos_weight` in Stage 2. Optimiser: Adam with learning rate 0.001.
