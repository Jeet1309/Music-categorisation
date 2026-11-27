# Music Categorisation — Analysis and Classification of Audio Files Using MFCC Features

Course project for **DS203** (Minor in Center for Machine Intelligence and Data Science), IIT Bombay — Guide: **Prof. Vinay Kulkarni** (Aug – Nov 2024).

Classify songs by **genre** and by **artist** using **MFCC (Mel-Frequency Cepstral Coefficients)**, comparing an unsupervised pipeline (clustering + classification) against supervised models (Neural Network, SVM).

**Team:** Jeet Gurbani (23B0023) · Chaitanya Patel (23B028) · Shreeram Jadhav (23B0033) · Falguni Kashyap (23B0058)

📄 Full report: [`DS203 Project.pdf.pdf`](DS203%20Project.pdf.pdf)

---

## Problem

Given a set of unlabeled songs (only their MFCC CSVs), assign each to one of six categories:

| Label | ID |
|---|---|
| Asha Bhosle | 0 |
| Bhaav Geet | 1 |
| Jana Gana Mana | 2 |
| Kishore Kumar | 3 |
| Lavni | 4 |
| Michael Jackson | 5 |

This mixes **genre** classes (Bhaav Geet, Lavni, National Anthem) with **artist** classes (Asha Bhosle, Kishore Kumar, Michael Jackson), which is what makes the problem hard — several classes overlap in timbre and instrumentation.

## Approach

Each song is represented by a CSV of **20 MFCC coefficients** over time. From every coefficient we compute 11 summary statistics, giving **220 features per song**:

`mean · std · 25th percentile · median · 75th percentile · max · min · kurtosis · skew · entropy · RMS`

RMS separates high-energy genres (Lavni) from soft ones (Bhaav Geet); spectral bandwidth helps separate female from male vocalists.

### 1. EDA & PCA — `EDA, PCA and clustering.ipynb`
- Loaded per-song MFCC CSVs → mean/variance per coefficient (40 features)
- KDE plots of MFCC means, correlation heatmap, box plots for outlier detection
- PCA + cumulative explained-variance curve to pick a compact representation

### 2. Unsupervised pipeline (clustering → classification)
- Clustered the **116 unlabeled songs** into 6 clusters with **GMM, K-Means and Agglomerative**, compared on Silhouette, Davies–Bouldin and Calinski–Harabasz
- Trained **MLP, Random Forest and Gradient Boosting** on the cluster labels (80:20 split, GridSearchCV)
- Used the best classifier to assign the held-out labeled songs (10 per category) to clusters, then mapped cluster → category by majority vote

| Model | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ |
|---|---|---|---|
| GMM | 0.4481 | 0.8305 | 152.19 |
| **K-Means** | **0.4769** | 0.7677 | **206.91** |
| Agglomerative | 0.4698 | **0.7225** | 186.43 |

Cluster-label classifiers:

| Classifier | Accuracy | F1 |
|---|---|---|
| MLP | 0.26 | 0.11 |
| **Random Forest** | **0.87** | **0.86** |
| Gradient Boosting | 0.78 | — |

**Outcome:** Michael Jackson songs all landed in cluster 3, but Kishore Kumar and Jana Gana Mana both leaked into cluster 0 — the unsupervised mapping is not reliable enough, which motivated the supervised approach.

### 3. Supervised approach — `NN_supervised.ipynb`, `svm_approach.ipynb`
Trained on a **self-curated labeled dataset of 608 songs** (6 classes, 220 features each). Data was shuffled before training to stabilise the loss.

**Neural Network (Keras):** `Flatten → Dense(128) → Dropout(0.3) → Dense(128) → Dropout(0.3) → Dense(64) → Dropout(0.3) → Dense(32) → Dense(6, softmax)`, lr `1e-5`, 200 epochs, batch size 32, categorical cross-entropy. Compared **Adam, RMSprop and Lion** — **RMSprop** gave the best validation accuracy and was used for prediction.

**SVM:** grid search over `C ∈ {0.1, 1, 10}`, `gamma ∈ {scale, 0.01, 0.1}`, `kernel ∈ {linear, rbf, poly}`.

| Model | Best config | Accuracy |
|---|---|---|
| SVM | C=10, gamma=0.1, kernel=poly | 0.779 |
| Random Forest (on cluster labels) | n_estimators=200, max_depth=10 | 0.870 |
| **Neural Network** | RMSprop, lr=1e-5, 200 epochs | **best confidence** |

**Final choice: the Neural Network**, because its predicted probabilities were consistently the most confident and it separated artist-level classes (Michael Jackson, Kishore Kumar) almost perfectly.

### Bonus: gender classification
Using confidence patterns across the Asha Bhosle (female), Kishore Kumar and Michael Jackson (male) classes, the model flagged songs likely sung by **male only**, **female only**, or **both** — e.g. `76, 105, 109, 12, 89, 108-MFCC.csv` as duets.

## Results

- NN predictions were near-certain (p ≈ 0.99–1.00) for Michael Jackson, Kishore Kumar and Bhaav Geet songs
- Lavni was the hardest class (top probability only ≈ 0.62–0.86), consistent with it sharing rhythmic/energy traits with other categories
- Unsupervised clustering alone was insufficient; supervised models were required for reliable labels

## Dataset

⚠️ **The dataset is not included in this repository.**

- **Labeled training set:** 608 songs collected manually by the team, organised as `Mfcc_training datset/<class_name>/<n>-MFCC.csv`
- **Unlabeled test set:** 116 songs given as `MFCC-files-v2-20241027/<n>-MFCC.csv` (files `38`, `102`, `105` were dropped as clustering outliers)
- Each CSV is a 20 × N matrix — 20 MFCC coefficients per frame, frames along the other axis
- MFCCs were extracted with **librosa**; the raw audio and feature CSVs are not public, so the notebooks cannot be re-run end-to-end as-is

## Repository structure

```
├── EDA, PCA and clustering.ipynb   # EDA, PCA, GMM/K-Means/Agglomerative, RF/MLP/GB on clusters
├── NN_supervised.ipynb             # Keras NN (Adam/RMSprop/Lion) + prediction on unlabeled set
├── svm_approach.ipynb              # SVM grid search + prediction on unlabeled set
├── DS203 Project.pdf.pdf           # Project report (50 slides)
└── README.md
```

## Running the notebooks

```bash
pip install numpy pandas scipy scikit-learn tensorflow keras librosa polars matplotlib seaborn tqdm joblib
```

Then update the hardcoded paths before running:

| Notebook | Variable | Default |
|---|---|---|
| `EDA, PCA and clustering.ipynb` | `mfcc_dir` / `directory_path` | `E7\FOLDER` |
| `NN_supervised.ipynb` | `load_and_preprocess_data(...)` | `Mfcc_training datset` |
| `NN_supervised.ipynb` | `test_directory` | `MFCC-files-v2-20241027` |
| `svm_approach.ipynb` | `load_and_preprocess_data(...)` | `Mfcc_training datset` |

## Limitations

- MFCC statistics are averaged over the whole song, so temporal structure (verse/chorus, rhythm changes) is lost
- Artist classification is easier than genre classification for this feature set — the model can latch onto vocal timbre
- Class overlap (Lavni vs. Bhaav Geet, Kishore Kumar vs. Jana Gana Mana) caps accuracy around 78–87%
- Notebooks contain absolute local paths and were written for the authors' machines
