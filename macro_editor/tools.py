"""Small image helpers shared by the engine."""
import cv2
import numpy as np


def smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def blur(x, sigma):
    """Gaussian blur; wide ones run on a smaller copy."""
    k = int(sigma / 4)
    if k < 2:
        return cv2.GaussianBlur(x, (0, 0), max(sigma, .3))
    h, w = x.shape[:2]
    if min(h, w) // k < 8:
        return cv2.GaussianBlur(x, (0, 0), sigma)
    small = cv2.resize(x, (w // k, h // k), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / k), (w, h), interpolation=cv2.INTER_LINEAR)


def edge_smooth(x, radius, eps):
    """Self-guided filter: removes grain, keeps edges."""
    k = (2 * int(radius) + 1,) * 2
    mean = cv2.blur(x, k)
    var = cv2.blur(x * x, k) - mean * mean
    a = var / (var + eps)
    return cv2.blur(a, k) * x + cv2.blur(mean * (1 - a), k)


def fit(x, size, area=True):
    if x.shape[1::-1] == tuple(size):
        return x
    shrink = x.shape[1] > size[0]
    return cv2.resize(x, tuple(size), interpolation=cv2.INTER_AREA if shrink and area else cv2.INTER_CUBIC)


def cut(x, box):
    h, w = x.shape[:2]
    l, t = round(box[0] * w), round(box[1] * h)
    return x[t:t + round(box[3] * h), l:l + round(box[2] * w)]
