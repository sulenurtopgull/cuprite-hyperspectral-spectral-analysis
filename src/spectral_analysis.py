import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def sample_pixels(pixels, sample_size, random_state):
    rng = np.random.default_rng(random_state)
    if pixels.shape[0] <= sample_size:
        return pixels
    indices = rng.choice(pixels.shape[0], size=sample_size, replace=False)
    return pixels[indices]


def fit_pca(pixels, n_components, sample_size, random_state):
    sample = sample_pixels(pixels, sample_size, random_state)
    scaler = StandardScaler()
    sample_scaled = scaler.fit_transform(sample)
    pca = PCA(n_components=n_components, random_state=random_state)
    pca.fit(sample_scaled)
    return scaler, pca


def transform_pca(pixels, scaler, pca, batch_size=50000):
    transformed = np.zeros((pixels.shape[0], pca.n_components_), dtype=np.float32)
    for start in range(0, pixels.shape[0], batch_size):
        end = start + batch_size
        transformed[start:end] = pca.transform(scaler.transform(pixels[start:end]))
    return transformed


def fit_kmeans(features, n_clusters, sample_size, random_state):
    sample = sample_pixels(features, sample_size, random_state)
    rng = np.random.default_rng(random_state)
    centers = sample[rng.choice(sample.shape[0], size=n_clusters, replace=False)].copy()

    for _ in range(100):
        labels = _nearest_center(sample, centers)
        new_centers = centers.copy()
        for cluster_id in range(n_clusters):
            members = sample[labels == cluster_id]
            if members.size > 0:
                new_centers[cluster_id] = members.mean(axis=0)
        if np.allclose(centers, new_centers, rtol=1e-4, atol=1e-4):
            break
        centers = new_centers

    return centers.astype(np.float32)


def predict_clusters(model, features, batch_size=50000):
    labels = np.zeros(features.shape[0], dtype=np.int32)
    for start in range(0, features.shape[0], batch_size):
        end = start + batch_size
        labels[start:end] = _nearest_center(features[start:end], model)
    return labels


def _nearest_center(features, centers):
    distances = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


def cluster_spectra(pixels, labels, n_clusters):
    rows = []
    spectra = []
    for cluster_id in range(n_clusters):
        cluster_pixels = pixels[labels == cluster_id]
        mean_spectrum = cluster_pixels.mean(axis=0)
        spectra.append(mean_spectrum)
        rows.append(
            {
                "cluster_id": cluster_id,
                "pixel_count": int(cluster_pixels.shape[0]),
                "mean_reflectance": float(mean_spectrum.mean()),
                "max_reflectance": float(mean_spectrum.max()),
            }
        )
    return np.asarray(spectra), rows


def spectral_angle_map(pixels, target_spectrum, eps=1e-12):
    numerator = pixels @ target_spectrum
    denominator = np.linalg.norm(pixels, axis=1) * np.linalg.norm(target_spectrum)
    cosine = np.clip(numerator / np.maximum(denominator, eps), -1.0, 1.0)
    return np.arccos(cosine)
