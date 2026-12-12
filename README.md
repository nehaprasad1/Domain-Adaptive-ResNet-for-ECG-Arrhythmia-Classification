# ECG Heartbeat Arrhythmia Classification: Domain-Adaptive 1D CNN

A solution for the Kaggle competition **NPPE-2 T2-26: ECG Heartbeat Arrhythmia Classification**. It sorts single heartbeats into 4 classes. The model is a residual 1D CNN with temporal attention and a separate branch for rhythm and shape features. It is trained with **weighted focal loss** plus **CORAL domain adaptation**, which pulls the model's internal features for train and test closer together.

**Result:** out-of-fold (OOF) macro F1 = **0.9201** (5-fold CV, accuracy 98.74%).

---

## Dataset

| File | Rows | Columns |
|---|---|---|
| `train.csv` | 71,748 | 255 (`id`, 250 signal samples, 3 RR features, `label`) |
| `test.csv` | 68,914 | 254 (no `label`) |

- `sig_0` … `sig_249`: 250 samples of one heartbeat
- `pre_rr`, `post_rr`, `rr_ratio`: the time gap to the previous beat, the gap to the next beat, and their ratio
- `label`: one of 4 classes, 0–3

Class balance in train:

| Class | Count | Share |
|---|---|---|
| 0 | 45,000 | 62.7% |
| 1 | 3,599 | 5.0% |
| 2 | 22,552 | 31.4% |
| 3 | 597 | 0.8% |

> The code comments call class 2 VEB (ventricular ectopic beat). The other classes probably follow the AAMI grouping (0 = Normal, 1 = SVEB, 3 = Fusion), but the competition data doesn't confirm this.

Expected input paths (Kaggle):

```
/kaggle/input/competitions/nppe-2-t-2-26-ecg-heartbeat-arrhythmia-classification/nppe2_dataset/train.csv
/kaggle/input/competitions/nppe-2-t-2-26-ecg-heartbeat-arrhythmia-classification/nppe2_dataset/test.csv
```

---

## Pipeline

### 1. Cleaning
- `±inf` is replaced with `NaN`, then filled with the column median. Train and test are each filled from their own medians.

### 2. Signal input (3 channels × 250 samples)
- Each beat is z-score normalised on its own
- Channel 0: the normalised signal
- Channel 1: its first derivative (`np.diff`)
- Channel 2: its second derivative

### 3. Tabular features (13 features, scaled with `RobustScaler`)
| Group | Features |
|---|---|
| Rhythm (clipped to physiological ranges) | `pre_rr` and `post_rr` clipped to [0.2, 3.0]; `rr_ratio` clipped to [0.1, 4.0] |
| Rhythm (derived) | `post − pre`, `abs(post − pre)`, `pre + post`, normalised difference, `pre / post`, `log1p(ratio)` |
| QRS shape (samples 90–160) | QRS area, estimated QRS width (area divided by peak height) |
| Segment energy | QRS/P energy ratio, QRS/T energy ratio (P = 20–80, QRS = 80–160, T = 160–240) |

The QRS-width and energy features are there to pick out the wide QRS complex typical of ventricular beats (class 2).

### 4. Model: `DomainAdaptiveECGNet`

```
Signal (3×250)
  └─ Stem: Conv1d(3→32, k7, stride 2) + BN + SiLU
  └─ ResBlock(32→64,  k7) → MaxPool(2)
  └─ ResBlock(64→128, k5) → MaxPool(2)
  └─ ResBlock(128→192, k3)
  └─ [Temporal attention pooling ‖ Global average pool ‖ Global max pool]  → 576
  └─ Linear(576→128) + LayerNorm + SiLU + Dropout

Tabular (13)
  └─ MLP: 13 → 64 → 32 (LayerNorm, SiLU, Dropout)

Fusion: concat(128 + 32) → 128   ← this embedding is used by the CORAL loss
Classifier: 128 → 64 → 4
```

Each residual block has two convolutions, each followed by BatchNorm and SiLU, then dropout, plus a 1×1 shortcut when the channel count changes.

### 5. Training
| Setting | Value |
|---|---|
| CV | `StratifiedKFold`, 5 folds, seed 42 |
| Epochs | 15 per fold; the epoch with the best validation macro F1 is kept |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-3 |
| Scheduler | CosineAnnealingLR (`T_max=15`, `eta_min=1e-5`) |
| Batch size | 256 for training, 512 for inference |
| Sampling | `WeightedRandomSampler`, weight ∝ 1/√(class count) |
| Classification loss | Weighted focal loss, γ = 2.0, class weights `[1.0, 2.0, 2.2, 3.2]` |
| Domain loss | CORAL between train and test embeddings, weight 0.035 |
| Gradient clipping | max norm 2.0 |
| Augmentation | time shift of ±2 samples (p 0.35), gain 0.95–1.05 (p 0.30), Gaussian noise σ 0.025 (p 0.25) |

**How CORAL is applied:** each training batch is paired with an equal-sized random batch of **unlabelled test** beats, already loaded on the GPU. Both go through the model in a single forward pass. The loss adds a penalty for the difference between the covariance of the train embeddings and the covariance of the test embeddings.

### 6. Inference
- 3-pass test-time augmentation (TTA): the original signal, the signal shifted −2 samples, and shifted +2 samples. The softmax outputs of the three are averaged.
- The test predictions of the 5 fold models are averaged, then `argmax` gives the final label.

---

## Results

### Best validation macro F1 per fold
| Fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Macro F1 | 0.9270 | 0.9215 | 0.9127 | 0.9190 | 0.9202 |

### Out-of-fold classification report
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 | 0.9968 | 0.9885 | 0.9926 | 45,000 |
| 1 | 0.9238 | 0.9764 | 0.9493 | 3,599 |
| 2 | 0.9897 | 0.9907 | 0.9902 | 22,552 |
| 3 | 0.6738 | 0.8409 | 0.7481 | 597 |
| **Macro avg** | 0.8960 | 0.9491 | **0.9201** | 71,748 |

Class 3 is the weak spot. Its recall is high, but precision is about 0.67, so the model labels too many beats as class 3.

### Predicted test distribution
| Class | Count | Share |
|---|---|---|
| 0 | 59,446 | 86.26% |
| 1 | 2,302 | 3.34% |
| 2 | 6,913 | 10.03% |
| 3 | 253 | 0.37% |

Train is about 31% class 2, but the predictions put only about 10% of test beats in class 2. This points to a large shift in label mix or recording conditions between train and test, which is the reason for using domain adaptation.

---

## Output
`submission.csv` has two columns:

```
id,label
...
```

---

## How to run
1. Open the notebook on Kaggle with the competition dataset attached and a **GPU** turned on.
2. Run all cells. The test set is held on the GPU in full for CORAL sampling, so you need enough GPU memory for about 68.9k × 3 × 250 float32 values (around 200 MB).
3. `submission.csv` is written to the working directory.

To run it outside Kaggle, change `TRAIN_PATH` and `TEST_PATH` in the config cell.

### Requirements
```
python >= 3.9
torch
numpy
pandas
scikit-learn
```

---

## Notes and caveats
- **Transductive training:** CORAL uses the unlabelled test signals while training. Competition rules allowed this, but it means the models are fitted to this particular test set.
- **OOF score is slightly optimistic:** each fold's checkpoint is chosen by its macro F1 on that same validation fold, so the OOF macro F1 is a little higher than a truly held-out score would be.
- **Scaler and imputation:** `RobustScaler` is fitted on the full train set before the folds are split, and test missing values are filled from test's own medians. The effect is small, but neither step is strictly fold-safe.
- **Determinism:** seeds are fixed and cuDNN runs in deterministic mode. Results can still differ slightly between GPU types and with `num_workers > 0`.

## Possible improvements
- Tune the decision threshold for class 3, using the OOF probabilities, to raise its precision
- Use an early-stopping patience, or train for more epochs (several folds were still improving at epoch 15)
- Ensemble with gradient-boosted trees trained on the tabular features
- Try a model that sees neighbouring beats as context
