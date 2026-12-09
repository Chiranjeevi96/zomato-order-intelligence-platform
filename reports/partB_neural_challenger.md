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

## 3. Training loop

The 7,654 fit orders are served by a `DataLoader` in mini-batches of 256, shuffled every epoch with a
seeded generator (30 batches per epoch). Each batch follows five steps in order: `optimiser.zero_grad()`,
forward pass, loss, `loss.backward()`, `optimiser.step()`. Evaluation switches the model to `eval()`
mode (batch normalisation uses its stored running statistics) and runs inside `torch.no_grad()`, so no
gradients are tracked.

Check with one epoch: validation PR-AUC 0.0633 before training (close to the no-skill 0.066, as expected
for random weights) and 0.1476 after one epoch, with a training loss of 1.3644.

## 4. Scheduler, early stopping and checkpoint

Full training starts from a fresh network (seed 42). Learning-rate scheduler:
`ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` on validation PR-AUC. Early stopping on
validation PR-AUC with patience 8 and a cap of 60 epochs. The learning rate is read from
`optimizer.param_groups[0]['lr']`.

| Epoch | Training loss | Validation PR-AUC | Learning rate |
| ---: | ---: | ---: | ---: |
| 1 | 1.3644 | 0.1476 | 0.001000 |
| 2 | 1.1906 | 0.2012 | 0.001000 |
| 3 | 1.1265 | 0.2241 | 0.001000 |
| 4 | 1.0891 | 0.2453 | 0.001000 |
| 5 | 1.0587 | 0.2497 | 0.001000 |
| 6 | 1.0319 | 0.2631 | 0.001000 |
| 7 | 1.0155 | 0.2634 | 0.001000 |
| 8 | 0.9966 | 0.2630 | 0.001000 |
| 9 | 0.9788 | 0.2652 | 0.001000 |
| 10 | 0.9664 | **0.2659** (best) | 0.001000 |
| 11 | 0.9621 | 0.2655 | 0.001000 |
| 12 | 0.9423 | 0.2612 | 0.001000 |
| 13 | 0.9231 | 0.2623 | 0.001000 |
| 14 | 0.9151 | 0.2587 | 0.001000 |
| 15 | 0.9003 | 0.2613 | 0.000500 |
| 16 | 0.8978 | 0.2581 | 0.000500 |
| 17 | 0.8861 | 0.2599 | 0.000500 |
| 18 | 0.8826 | 0.2565 | 0.000500 |

Early stopping triggered after epoch 18 (no improvement for 8 epochs); the best weights are from
epoch 10. They were saved with `torch.save(model.state_dict(), 'models/cancel_mlp.pt')` (22.9 KB),
reloaded into a freshly constructed `CancelMLP`, and an `assert` confirms the validation logits match
(maximum difference 0.00e+00, limit 1e-6).

The training loss falls all the way to epoch 18, but validation PR-AUC peaks at epoch 10 and then slips: after that point the network is memorising the training orders rather than learning patterns that carry over. The scheduler halved the learning rate from epoch 15 after four epochs without improvement, which did not bring the score back, so early stopping ended training and kept the epoch 10 weights.

Reproducibility note: on Windows and Linux the training loss is identical in every epoch, but validation PR-AUC can differ in the fourth decimal place, because evaluation multiplies the whole validation set at once and the two systems round that calculation slightly differently. The best epoch, the stopping epoch and every test figure are the same.

## 5. Comparison with the best Stage 2 model and recommendation

Both models use the Stage 2 threshold rule: the threshold with the lowest expected cost
(INR 120 per missed cancellation, INR 15 per unnecessary call), chosen without the test set. Logistic
regression keeps its saved threshold of 0.10 (training out-of-fold probabilities); the network's
threshold of 0.61 was chosen on the validation set (lowest validation cost INR 5,282.13 per 1,000).

| Model (test set) | Threshold | PR-AUC | Recall | Precision | Cost per 1,000 orders (INR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage 2 logistic regression | 0.10 | **0.3260** | 0.5732 | **0.2113** | **5,468.23** |
| Stage 3 neural network | 0.61 | 0.2947 | 0.5860 | 0.1987 | 5,587.37 |

The network's threshold is much higher because the positive-class weight in its loss inflates its scores, so the cost-optimal cut-off moves up; this is why each model gets its own threshold from the same rule.

**Recommendation.** Serve the Stage 2 logistic regression. On the same test set it beats the network on ranking (PR-AUC 0.326 against 0.295) and on operating cost (INR 5,468 against INR 5,587 per 1,000 orders), while recall is almost the same (57% against 59%). It is also easier to trust and maintain: it has 30 parameters instead of 4,225, each coefficient can be read directly, and the pruned tree and SHAP analysis explain the same risk drivers in plain language. It is a 3.4 KB file that needs only scikit-learn, so serving is cheap and fast, while the network needs PyTorch and its own threshold (0.61) because its weighted loss inflates its scores. The network does not earn a place beside the Stage 2 model; it could be revisited if more data or new features become available.
