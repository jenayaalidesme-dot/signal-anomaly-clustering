# Signal Anomaly Clustering

**Unsupervised defect typing on industrial vibration signals — a two-stage HDBSCAN pipeline that goes beyond a binary normal/anomaly split to identify and characterise multiple defect sub-types.**

Research / data science work conducted for an industrial partner during my time at **CentraleSupélec**.

![Two-stage HDBSCAN clustering](figures/hdbscan_two_stage.png)

---

## The problem

A test campaign produces a large set of two-channel signals (≈ 150 tests, 37k feature rows). The goal is to separate normal-operation tests from defective ones — *without labels* — and, more importantly, to **identify the structure of the defective tests** so engineers can prioritise root-cause investigation. A flat binary split is not enough: there can be several distinct failure modes hidden inside the "anomaly" bucket.

## The approach

The pipeline takes raw signal features and produces a typed anomaly map in four steps.

**1. Feature extraction (upstream).** Each test produces 275 features per signal segment, split between two sensor channels (`e_*` and `y_*`). The feature set covers the full time-frequency-spectral domain — energy, entropy, peaks, slopes, FFT coefficients, MFCC, LPCC, wavelet decompositions, ECDF percentiles — in the spirit of the `tsfel` library. This step is upstream of this repository.

**2. Aggregation and standardisation.** Each test contributes hundreds of feature rows (one per signal window). I aggregate per-test using the per-feature maximum — biased toward picking up transient defect signatures rather than averaging them away — then standardise. This is implemented in `hdbscanv2.py` and produces a (150, 272) matrix where each row is a complete test.

**3. PCA + first-stage HDBSCAN.** I reduce to 10 principal components (preserves the bulk of variance while suppressing noise correlations between redundant features) and run HDBSCAN with `min_cluster_size=4`. The algorithm produces two normal-operation clusters (n=86 total) and a noise pool of n=64 tests flagged as anomalies.

**4. Second-stage HDBSCAN on the noise pool.** Rather than treating the 64 anomalies as a homogeneous set, I re-cluster them with HDBSCAN (`min_cluster_size=3`). This produces **four typed defect sub-types** (n = 4, 28, 14, 3) and 15 tests that remain isolated outliers — likely sensor artefacts or one-off failures that should be flagged for individual inspection rather than grouped.

The two-stage structure is the key methodological choice. A single-stage clustering with a small `min_cluster_size` would over-segment the normal modes; a single-stage with a larger one would collapse the defect sub-types into noise. Decoupling the two passes solves both problems at once.

## Why this beats a K-means baseline

For comparison I ran a standard K-means pipeline (PCA at 95% variance → K-means → elbow + silhouette).

![K-means baseline analysis](figures/kmeans_baseline.png)

Silhouette peaks at k = 2, giving the clean binary partition below:

![K-means binary split](figures/kmeans_clusters.png)

K-means correctly isolates the obvious defect group (n = 25) in the lower-right of PC space, but it cannot distinguish between the four defect families that HDBSCAN identifies, and it has no notion of "isolated anomaly" — every point must belong to a cluster. For an engineering team prioritising failure modes, that's the difference between "investigate 25 tests" and "investigate four root causes (n = 4, 28, 14, 3) plus 15 outliers."

## Repository layout

```
signal-anomaly-clustering/
├── README.md
├── figures/
│   ├── hdbscan_two_stage.png    Main result: two-stage HDBSCAN scatter
│   ├── kmeans_baseline.png      Elbow + silhouette
│   └── kmeans_clusters.png      K-means baseline (k=2)
└── src/
    ├── hdbscanv2.py             Final two-stage pipeline (test-level aggregation)
    ├── clusteringhdb.py         Earlier version (window-level, no aggregation)
    └── kmeans_baseline.py       K-means baseline with elbow + silhouette
```

## Stack

- `pandas`, `numpy`, `scikit-learn` (`StandardScaler`, `PCA`, `KMeans`, `silhouette_score`)
- `hdbscan` (density-based clustering with noise detection)
- `matplotlib`, `seaborn` for visualisation

## Data

The feature files (`pdfFeatures*.pkl`) are not included for confidentiality reasons. The figures in this repository were produced from the actual data; reproducing them requires the original test feature set. The methodology is fully described in the scripts and in this README.

---

## Context

Conducted during my 2A year at **CentraleSupélec** (specialisation: Data Science & AI) on industrial signal data provided under NDA. The partner name and physical interpretation of the defect sub-types are withheld; I am happy to discuss both in detail in a private setting.

**Author:** Jenaya Ali Desme — [LinkedIn](#) · [Portfolio](https://github.com/<your-username>)
