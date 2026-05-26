import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data_loader import flatten_image, load_cuprite, valid_pixel_mask
from spectral_analysis import (
    cluster_spectra,
    fit_kmeans,
    fit_pca,
    predict_clusters,
    spectral_angle_map,
    transform_pca,
)
from visualization import (
    save_angle_map,
    save_band,
    save_cluster_map,
    save_false_color,
    save_pca_rgb,
    save_spectral_signatures,
)


def run_analysis(project_root, n_components, n_clusters, sample_size, random_state):
    image = load_cuprite(project_root / "data")
    mask = valid_pixel_mask(image)
    pixels = flatten_image(image)[mask.reshape(-1)]

    scaler, pca = fit_pca(pixels, n_components, sample_size, random_state)
    features = transform_pca(pixels, scaler, pca)
    kmeans = fit_kmeans(features, n_clusters, sample_size, random_state)
    labels = predict_clusters(kmeans, features)
    spectra, cluster_rows = cluster_spectra(pixels, labels, n_clusters)

    height, width, _ = image.shape
    cluster_map = np.full(height * width, -1, dtype=np.int32)
    cluster_map[mask.reshape(-1)] = labels
    cluster_map = cluster_map.reshape(height, width)

    pca_cube = np.zeros((height * width, n_components), dtype=np.float32)
    pca_cube[mask.reshape(-1)] = features
    pca_cube = pca_cube.reshape(height, width, n_components)

    dominant_cluster = int(max(cluster_rows, key=lambda row: row["pixel_count"])["cluster_id"])
    target_cluster = int(max(cluster_rows, key=lambda row: row["mean_reflectance"])["cluster_id"])
    angle_scores = spectral_angle_map(pixels, spectra[target_cluster])
    angle_map = np.full(height * width, np.nan, dtype=np.float32)
    angle_map[mask.reshape(-1)] = angle_scores.astype(np.float32)
    angle_map = angle_map.reshape(height, width)

    figures_dir = project_root / "results" / "figures"
    metrics_dir = project_root / "results" / "metrics"
    artifacts_dir = project_root / "results" / "artifacts"
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    save_band(image, figures_dir / "cuprite_sample_band.png", "Cuprite")
    save_false_color(image, figures_dir / "cuprite_false_color.png", "Cuprite")
    save_pca_rgb(pca_cube, figures_dir / "cuprite_pca_rgb.png", "Cuprite")
    save_cluster_map(cluster_map, figures_dir / "cuprite_kmeans_cluster_map.png", "Cuprite")
    save_spectral_signatures(spectra, figures_dir / "cuprite_cluster_spectral_signatures.png", "Cuprite")
    save_angle_map(
        angle_map,
        figures_dir / "cuprite_spectral_angle_similarity_map.png",
        "Cuprite",
        target_cluster,
    )

    pd.DataFrame(cluster_rows).to_csv(metrics_dir / "cluster_summary.csv", index=False)
    summary = {
        "dataset": "Cuprite",
        "image_shape": list(image.shape),
        "valid_pixels": int(pixels.shape[0]),
        "pca_components": n_components,
        "pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "pca_cumulative_explained_variance": float(np.sum(pca.explained_variance_ratio_)),
        "kmeans_clusters": n_clusters,
        "sample_size": sample_size,
        "random_state": random_state,
        "dominant_cluster": dominant_cluster,
        "spectral_angle_target_cluster": target_cluster,
    }
    (metrics_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    np.save(artifacts_dir / "cluster_map.npy", cluster_map)
    np.save(artifacts_dir / "cluster_spectra.npy", spectra)
    np.save(artifacts_dir / "spectral_angle_map.npy", angle_map)
    joblib.dump({"scaler": scaler, "pca": pca, "kmeans_centers": kmeans}, artifacts_dir / "analysis_models.joblib")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run Cuprite spectral analysis and mineral zone mapping.")
    parser.add_argument("--pca-components", type=int, default=10)
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--sample-size", type=int, default=50000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()

    summary = run_analysis(
        project_root=args.project_root,
        n_components=args.pca_components,
        n_clusters=args.clusters,
        sample_size=args.sample_size,
        random_state=args.random_state,
    )
    print(
        f"Cuprite analysis complete: shape={summary['image_shape']}, "
        f"PCA cumulative variance={summary['pca_cumulative_explained_variance']:.4f}, "
        f"clusters={summary['kmeans_clusters']}, "
        f"target_cluster={summary['spectral_angle_target_cluster']}"
    )


if __name__ == "__main__":
    main()
