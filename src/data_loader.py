from pathlib import Path

import numpy as np
from scipy.io import loadmat


DATASET_FILE = "Cuprite_f970619t01p02_r02_sc03.a.rfl.mat"


def load_cuprite(data_dir):
    mat = loadmat(Path(data_dir) / DATASET_FILE)
    image = mat["X"].astype(np.float32)
    image[image < 0] = 0
    return image


def flatten_image(image):
    height, width, bands = image.shape
    return image.reshape(height * width, bands)


def valid_pixel_mask(image):
    return np.isfinite(image).all(axis=2) & (image.sum(axis=2) > 0)
