from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_band(image, output_path, title, band_index=None):
    if band_index is None:
        band_index = image.shape[2] // 2
    plt.figure(figsize=(8, 6))
    plt.imshow(image[:, :, band_index], cmap="gray")
    plt.title(f"{title} - Band {band_index}")
    plt.axis("off")
    _save(output_path)


def save_false_color(image, output_path, title, bands=(60, 100, 160)):
    rgb = np.stack([image[:, :, band] for band in bands], axis=-1).astype(np.float32)
    low, high = np.percentile(rgb, [2, 98])
    rgb = np.clip((rgb - low) / max(high - low, 1e-6), 0, 1)
    plt.figure(figsize=(8, 6))
    plt.imshow(rgb)
    plt.title(f"{title} - False Color Bands {bands}")
    plt.axis("off")
    _save(output_path)


def save_pca_rgb(pca_cube, output_path, title):
    rgb = pca_cube[:, :, :3].astype(np.float32)
    for channel in range(3):
        low, high = np.percentile(rgb[:, :, channel], [2, 98])
        rgb[:, :, channel] = np.clip((rgb[:, :, channel] - low) / max(high - low, 1e-6), 0, 1)
    plt.figure(figsize=(8, 6))
    plt.imshow(rgb)
    plt.title(f"{title} - PCA RGB")
    plt.axis("off")
    _save(output_path)


def save_cluster_map(cluster_map, output_path, title):
    plt.figure(figsize=(8, 6))
    plt.imshow(cluster_map, cmap="tab20")
    plt.title(f"{title} - K-Means Spectral Zones")
    plt.axis("off")
    plt.colorbar(fraction=0.046, pad=0.04)
    _save(output_path)


def save_spectral_signatures(spectra, output_path, title):
    plt.figure(figsize=(10, 6))
    for cluster_id, spectrum in enumerate(spectra):
        plt.plot(spectrum, linewidth=1.2, label=f"Cluster {cluster_id}")
    plt.xlabel("Spectral band")
    plt.ylabel("Reflectance value")
    plt.title(f"{title} - Cluster Mean Spectral Signatures")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    _save(output_path)


def save_angle_map(angle_map, output_path, title, cluster_id):
    plt.figure(figsize=(8, 6))
    plt.imshow(angle_map, cmap="viridis_r")
    plt.title(f"{title} - Spectral Angle Similarity to Cluster {cluster_id}")
    plt.axis("off")
    plt.colorbar(fraction=0.046, pad=0.04, label="Angle, radians")
    _save(output_path)


def _save(output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
