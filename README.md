# Cuprite Hyperspectral Spectral Analysis

This project performs unsupervised spectral analysis on the Cuprite hyperspectral scene. Cuprite is a widely used AVIRIS benchmark scene for mineral mapping and spectral analysis.

The project demonstrates:

- Cuprite hyperspectral cube loading
- False-color visualization
- PCA-based dimensionality reduction
- Unsupervised K-Means spectral zone mapping
- Cluster-level spectral signature extraction
- Spectral Angle Mapper style similarity mapping to a selected representative spectral target

## Dataset

Dataset source: https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes

Local file:

- `Cuprite_f970619t01p02_r02_sc03.a.rfl.mat`

Data variable:

- `X`: `512 x 614 x 224`

Cuprite does not include a ground-truth class map in this benchmark file, so this project focuses on unsupervised spectral exploration rather than supervised accuracy reporting.

## Method

The pipeline uses:

1. Standardization of spectral vectors
2. PCA with 10 components
3. K-Means clustering in PCA space with 8 spectral zones
4. Mean spectral signature extraction for each cluster
5. Spectral angle similarity mapping to the cluster with the highest mean reflectance

## Results

| Item | Value |
|---|---:|
| Image shape | `512 x 614 x 224` |
| Valid pixels | 314,368 |
| PCA components | 10 |
| PCA cumulative explained variance | 0.9832 |
| K-Means clusters | 8 |
| Dominant cluster | 0 |
| Spectral angle target cluster | 1 |

Cluster summary:

| Cluster | Pixel Count | Mean Reflectance | Max Reflectance |
|---:|---:|---:|---:|
| 0 | 67,432 | 2421.31 | 6698.76 |
| 1 | 12,755 | 3126.80 | 5985.35 |
| 2 | 31,487 | 2431.28 | 6671.42 |
| 3 | 18,123 | 1982.00 | 9662.35 |
| 4 | 45,166 | 2840.44 | 6778.92 |
| 5 | 29,090 | 2608.53 | 7258.19 |
| 6 | 55,419 | 2226.41 | 7321.37 |
| 7 | 54,896 | 2641.12 | 6806.74 |

Full outputs:

- `results/metrics/analysis_summary.json`
- `results/metrics/cluster_summary.csv`

## Visual Results

Sample band:

![Cuprite Sample Band](results/figures/cuprite_sample_band.png)

False-color image:

![Cuprite False Color](results/figures/cuprite_false_color.png)

PCA RGB visualization:

![Cuprite PCA RGB](results/figures/cuprite_pca_rgb.png)

K-Means spectral zone map:

![Cuprite KMeans Cluster Map](results/figures/cuprite_kmeans_cluster_map.png)

Cluster mean spectral signatures:

![Cuprite Cluster Spectral Signatures](results/figures/cuprite_cluster_spectral_signatures.png)

Spectral angle similarity map:

![Cuprite Spectral Angle Similarity Map](results/figures/cuprite_spectral_angle_similarity_map.png)

## Key Findings

- The first 10 PCA components explain 98.32% of the spectral variance, indicating strong dimensional redundancy in the hyperspectral cube.
- K-Means produces spatially coherent spectral zones that can be used as a first-pass mineral exploration map.
- Cluster-level spectral signatures provide interpretable spectral profiles for comparing different material zones.
- The spectral angle similarity map highlights pixels spectrally close to the selected representative target cluster.

## Project Structure

```text
proje3/
  data/             # Local Cuprite .mat file, not tracked by Git
  notebooks/        # Exploratory notebooks
  src/              # Python source code
  results/
    figures/        # Visual outputs
    metrics/        # JSON/CSV summaries
    artifacts/      # Local model/maps, not tracked by Git
```

## Reproduce

Use Python 3. On this machine, `python` points to Python 2.7, so use `py -3`.

```powershell
py -3 src\run_analysis.py --pca-components 10 --clusters 8 --sample-size 50000 --random-state 42
```

Large `.mat` files and generated `.npy`/`.joblib` artifacts are intentionally excluded from Git.
