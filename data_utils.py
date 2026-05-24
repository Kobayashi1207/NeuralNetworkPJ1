import gzip
from struct import unpack
import numpy as np


def load_mnist_images(path, flatten=True):
    with gzip.open(path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols)
    imgs = imgs.astype(np.float64) / 255.0
    if flatten:
        return imgs.reshape(num, rows * cols)
    return imgs[:, None, :, :]


def load_mnist_labels(path):
    with gzip.open(path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
    return labels


def train_valid_split(images, labels, valid_size=10000, seed=309, idx_path=None):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(np.arange(images.shape[0]))
    if idx_path is not None:
        import pickle
        with open(idx_path, 'wb') as f:
            pickle.dump(idx, f)
    images = images[idx]
    labels = labels[idx]
    valid_imgs = images[:valid_size]
    valid_labs = labels[:valid_size]
    train_imgs = images[valid_size:]
    train_labs = labels[valid_size:]
    return train_imgs, train_labs, valid_imgs, valid_labs


def add_gaussian_noise(images, sigma=0.1):
    noisy = images + np.random.normal(0, sigma, size=images.shape)
    return np.clip(noisy, 0.0, 1.0)


def translate_images_flat(images, shift_y=1, shift_x=1):
    """Simple robustness transform for flattened 28x28 images."""
    is_flat = images.ndim == 2
    x = images.reshape(-1, 28, 28) if is_flat else images.squeeze(1)
    out = np.zeros_like(x)
    src_y0 = max(0, -shift_y)
    src_y1 = min(28, 28 - shift_y)
    dst_y0 = max(0, shift_y)
    dst_y1 = min(28, 28 + shift_y)
    src_x0 = max(0, -shift_x)
    src_x1 = min(28, 28 - shift_x)
    dst_x0 = max(0, shift_x)
    dst_x1 = min(28, 28 + shift_x)
    out[:, dst_y0:dst_y1, dst_x0:dst_x1] = x[:, src_y0:src_y1, src_x0:src_x1]
    return out.reshape(images.shape) if is_flat else out[:, None, :, :]
