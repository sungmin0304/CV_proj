import numpy as np


def sobel(gray):
    a = np.pad(gray.astype(np.float64), 1, mode="reflect")
    right = a[:-2, 2:] + 2 * a[1:-1, 2:] + a[2:, 2:]
    left = a[:-2, :-2] + 2 * a[1:-1, :-2] + a[2:, :-2]
    bottom = a[2:, :-2] + 2 * a[2:, 1:-1] + a[2:, 2:]
    top = a[:-2, :-2] + 2 * a[:-2, 1:-1] + a[:-2, 2:]
    return (right - left) / 8, (bottom - top) / 8


def gaussian(image, sigma):
    radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1)
    weights = np.exp(-(x ** 2) / (2 * sigma ** 2))
    weights /= weights.sum()

    height, width = image.shape
    padded = np.pad(image, ((0, 0), (radius, radius)), mode="reflect")
    horizontal = np.zeros_like(image, dtype=np.float64)
    for i, weight in enumerate(weights):
        horizontal += weight * padded[:, i:i + width]

    padded = np.pad(horizontal, ((radius, radius), (0, 0)), mode="reflect")
    result = np.zeros_like(horizontal)
    for i, weight in enumerate(weights):
        result += weight * padded[i:i + height, :]
    return result


def harris_response(gray, sigma=1.5, k=0.05):
    ix, iy = sobel(gray)
    a = gaussian(ix * ix, sigma)
    b = gaussian(ix * iy, sigma)
    c = gaussian(iy * iy, sigma)
    det = a * c - b * b
    trace = a + c
    return det - k * trace ** 2


def local_peaks(response, fraction=0.01, radius=2, border=12):
    h, w = response.shape
    cutoff = max(0.0, fraction * float(response.max()))
    keep = response > cutoff
    if border > 0:
        keep[:border, :] = keep[-border:, :] = False
        keep[:, :border] = keep[:, -border:] = False

    padded = np.pad(response, radius, constant_values=-np.inf)
    for row in range(2 * radius + 1):
        for col in range(2 * radius + 1):
            if row == radius and col == radius:
                continue
            neighbor = padded[row:row + h, col:col + w]
            keep &= response > neighbor

    y, x = np.nonzero(keep)
    scores = response[y, x]
    order = np.argsort(-scores, kind="stable")
    xy = np.column_stack((x, y))
    return xy[order], scores[order]


def detect_harris(gray, sigma=1.5, k=0.05, fraction=0.01, radius=2, border=12):
    response = harris_response(gray, sigma, k)
    return local_peaks(response, fraction, radius, border)
