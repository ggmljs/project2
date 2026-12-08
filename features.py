"""Deterministic image features; no validation/test statistics are fitted here."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from skimage.feature import hog


def shift_images(images, dr, dc):
    out = np.zeros_like(images)
    h, w = images.shape[1:]
    out[:, max(0, dr):h + min(0, dr), max(0, dc):w + min(0, dc)] = images[
        :, max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)]
    return out


def augment_digits(X, y):
    images = np.asarray(X).reshape(-1, 8, 8)
    expanded = np.concatenate([shift_images(images, dr, dc)
                               for dr, dc in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]])
    return expanded.reshape(-1, 64), np.tile(y, 5)


def centered(images):
    rows, cols = np.indices((8, 8))
    result = []
    for im in images:
        total = im.sum()
        if total <= 0:
            result.append(im.copy())
            continue
        dr = int(np.rint(3.5 - (im * rows).sum() / total))
        dc = int(np.rint(3.5 - (im * cols).sum() / total))
        result.append(shift_images(im[None], dr, dc)[0])
    return np.asarray(result)


def deskewed(images, strength=1):
    from scipy.ndimage import map_coordinates
    rows, cols = np.indices((8, 8), dtype=float)
    result = []
    for im in images:
        total = im.sum()
        if total <= 0:
            result.append(im.copy())
            continue
        r, c = (im * rows).sum() / total, (im * cols).sum() / total
        variance = (im * (rows - r) ** 2).sum()
        alpha = 0 if variance < 1e-9 else strength * (im * (rows - r) * (cols - c)).sum() / variance
        result.append(map_coordinates(im, [rows, cols + alpha * (rows - r)],
                                      order=1, mode="grid-constant", cval=0, prefilter=False))
    return np.asarray(result)


class DigitFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, kind="raw"):
        self.kind = kind

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        images = np.asarray(X, dtype=float).reshape(-1, 8, 8)
        if self.kind == "center":
            images = centered(images)
        elif self.kind in ("deskew", "deskew_half"):
            images = centered(deskewed(images, .5 if self.kind == "deskew_half" else 1))
        flat = images.reshape(len(images), -1)
        if self.kind not in ("blocks", "profiles"):
            return flat
        blocks = images.reshape(-1, 4, 2, 4, 2).mean(axis=(2, 4)).reshape(len(images), -1)
        if self.kind == "blocks":
            return np.c_[flat, blocks]
        total = images.sum(axis=(1, 2))[:, None] + 1e-9
        return np.c_[flat, blocks, images.sum(axis=2) / total * 8,
                     images.sum(axis=1) / total * 8]


class FashionFeatures(TransformerMixin, BaseEstimator):
    """HOG plus garment silhouette/pooled intensity or a second spatial scale.

    The shape branch targets the validation confusions among upper garments:
    row/column projections encode body/sleeve proportions, 4x4 block means
    retain interior intensity, and foreground row spans describe the silhouette.
    Threshold 0.10 and HOG settings are fixed before final test evaluation.
    """
    def __init__(self, kind="hog", orientations=9, pixels_per_cell=(4, 4),
                 cells_per_block=(2, 2), block_norm="L2-Hys"):
        self.kind = kind
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.block_norm = block_norm

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        images = np.asarray(X).reshape(-1, 28, 28)
        if self.kind == "pixels":
            return images.reshape(len(images), -1)
        def extract(cell):
            return np.asarray([hog(im, orientations=self.orientations,
                                   pixels_per_cell=tuple(cell),
                                   cells_per_block=tuple(self.cells_per_block),
                                   block_norm=self.block_norm) for im in images])
        features = extract(self.pixels_per_cell)
        if self.kind in ("hog_multiscale", "hog_multiscale_shape"):
            features = np.c_[features, extract((7, 7))]
        if self.kind in ("hog_shape", "hog_multiscale_shape"):
            pooled = images.reshape(-1, 7, 4, 7, 4).mean(axis=(2, 4)).reshape(len(images), -1)
            mask = images > .10
            left = mask.argmax(axis=2)
            right = 27 - mask[:, :, ::-1].argmax(axis=2)
            spans = np.where(mask.any(axis=2), (right - left + 1) / 28, 0)
            features = np.c_[features, images.mean(axis=2), images.mean(axis=1), pooled, spans]
        return features
