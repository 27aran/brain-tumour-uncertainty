# Brain Tumor MRI Classification with Uncertainty Quantification

A deep learning project for classifying brain tumors from MRI scans, with a focus on **calibrated, trustworthy uncertainty estimation** rather than pure accuracy optimization.

## Motivation

Most classification models output a prediction plus a softmax "confidence" score — but this value is often **not calibrated** in modern neural networks: a model that says "95% confident" frequently turns out to be right less often than 95% of the time (overconfidence). This is especially dangerous in a medical context, where clinicians might rely on this number without knowing it can be misleading.

This project investigates how well an image classifier for brain tumors is actually calibrated, and applies two standard techniques to check and improve this:

- **Temperature Scaling** – corrects a model's global over-/underconfidence
- **Conformal Prediction** – instead of a single predicted class, produces a *prediction set* with a statistically guaranteed coverage level (e.g. "the true label is contained in this set with ≥90% probability")

The approach builds on experience from an internship in uncertainty quantification (calibration methods, conformal prediction, Bayesian neural networks applied to field data from battery-electric vehicles) and transfers this methodology to a new problem: computer vision in a medical context.

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle), 4 classes:
- Glioma
- Meningioma
- No tumor
- Pituitary

The dataset is a combination of three source datasets (figshare, SARTAJ, Br35H).

## ⚠️ Key Finding: Data Leakage in the Dataset

An initial training run reached a suspiciously high validation accuracy of ~99% after just a few epochs — a classic red flag. Investigation and a custom analysis revealed:

1. **Exact hashing (MD5)** found 187 byte-identical duplicates between the training and testing splits.
2. Since accuracy remained unusually high afterwards, **perceptual hashing** (`imagehash`, Hamming distance threshold ≤ 5) was applied as well. This found **2057 additional near-duplicates** (~29% of the dataset) — likely differently compressed/resized copies of identical or highly similar scans.
3. After cleanup (training data takes precedence on duplicates; affected images were removed from the testing split), test accuracy dropped to a considerably more realistic value.

Many publicly available analyses of this dataset (including numerous Kaggle notebooks) report accuracy values around 99% — consistent with the leakage issue found here, suggesting these numbers likely reflect the same data leakage effect rather than genuine generalization.

**Known remaining limitation:** The dataset does not provide patient IDs. It is therefore not possible to fully rule out that different MRI slices from the same patient are distributed across different splits ("patient-level leakage"). This risk cannot be eliminated with the available metadata.

## Methodology

**1. Data preparation**
- 4-way split: Train (70%) / Validation (15%) / Calibration (15%) / Test (untouched original test split)
- The calibration set is used exclusively for temperature scaling and conformal prediction, never for training
- Data augmentation (flip, rotation) applied only to the training split, to avoid leaking augmentation effects into val/cal/test

**2. Model**
- ResNet18, pretrained on ImageNet (transfer learning)
- Final fully connected layer replaced (4 instead of 1000 classes)
- Manually implemented PyTorch training loop (no high-level wrapper), Adam optimizer, cross-entropy loss

**3. Calibration — Temperature Scaling**
- A single scaling parameter T is fit on the calibration set to scale the logits before softmax: `softmax(logits / T)`
- Does not change the prediction itself (accuracy stays the same), only the reliability of the confidence values
- Evaluated via Expected Calibration Error (ECE) and reliability diagrams

**4. Conformal Prediction**
- Nonconformity score per image: `1 − P(true label)`
- A threshold (quantile) is computed on the calibration set, including a finite-sample correction
- For each test image, a *prediction set* is built: all classes whose score falls below the threshold (plus a safeguard so the top-1 class is never excluded)
- Result: instead of a single prediction, a set with a statistical coverage guarantee

## Results

Data after deduplication: 4,118 training images (split into 2,882 train / 617 validation / 619 calibration) and 838 test images.

| Metric | Value |
|---|---|
| Test accuracy (after leakage cleanup) | 90.7% |
| Optimal temperature T (fitted on calibration set) | 1.05 |
| ECE on calibration set: before → after temperature scaling | 0.0168 → 0.0159 |
| **ECE on test set: before → after temperature scaling** | **0.0558 → 0.0529** |
| Coverage at 90% target (conformal prediction) | 90.26% (empirical) |
| Coverage at 99% target (conformal prediction) | 94.75% (empirical) |
| Avg. prediction set size (99% target) | 1.28 |
| Share of sets with 1 class / all 4 classes (99% target) | 79.4% / 1.6% |

**Interpretation:**

- **Calibration does not transfer to the test set.** On the calibration set the model looks well calibrated (ECE 0.017), and temperature scaling barely changes anything (T = 1.05). On the test set, however, the ECE is more than three times higher (0.056), and temperature scaling fitted on the calibration set only reduces it slightly (0.053). Temperature scaling cannot fix this, because it assumes calibration and test data come from the same distribution.
- **The coverage shortfall at 99% points to the same cause.** Conformal prediction guarantees coverage for any calibration set size, as long as calibration and test data are exchangeable. With 619 calibration images, the empirical coverage at a 99% target should only vary by roughly ±0.4 percentage points. A result of 94.75% is far outside that range, so small-sample noise does not explain it.
- **Likely reason: the splits are not exchangeable.** Validation and calibration data are drawn from the original training folder, while the test set is the original test split, which deduplication altered further: every test image that was a near-duplicate of a training image was removed. What remains in the test set is, by construction, less similar to the training data than the calibration set is. This is a direct consequence of fixing the leakage, and it shows that guarantees from calibration and conformal prediction only hold under the distribution they were fitted on.
- At the 90% target, coverage is close to its goal (90.26%), so the shift mainly affects the high-confidence tail.
- Prediction sets still adapt as expected: about 79% of test images get a single class, while the most uncertain 1.6% keep all four classes.

## Reliability Diagrams

`results/figures/reliability.png` (before calibration)
`results/figures/calibrated_reliability.png` (after calibration)

## Setup

```bash
pip install -r requirements.txt
```

The dataset is downloaded automatically via `kagglehub` on first run.

**Run the pipeline:**
```bash
python scripts/del_dup_dataset.py   # remove duplicates/near-duplicates (modifies the kagglehub cache in place)
python -m src.train                 # train model, save checkpoint
python -m src.evaluate              # test accuracy
python -m src.calibration           # temperature scaling, ECE, conformal prediction
```

All commands are run from the repository root.

**Demo:**
```bash
python -m app.demo
```
Starts a Gradio app where you can upload an MRI image and get calibrated class probabilities plus a conformal prediction set. Requires a trained checkpoint in `checkpoints/`.

## Project Structure

```
brain-tumor-uncertainty/
├── scripts/
│   └── del_dup_dataset.py
├── src/
│   ├── paths.py
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── calibration.py
│   └── evaluate.py
├── app/
│   └── demo.py
├── results/figures/
└── checkpoints/
```

## Limitations

- Patient-level leakage cannot be fully ruled out (no patient IDs available in the dataset)
- Calibration and test data are not exchangeable (see Results), so the ECE and coverage achieved on the calibration set do not carry over to the test set
- Temperature scaling is a global, class-agnostic correction — it does not address class-specific calibration errors

## Disclaimer

This is a research and learning project. It is **not a medical device** and must not be used for clinical diagnosis.

## Tech Stack

Python, PyTorch, torchvision, torchmetrics, scikit-learn, imagehash, Kaggle Hub, Matplotlib