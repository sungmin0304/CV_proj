import csv
import json

import cv2
import numpy as np

from harris import gaussian, sobel
from sift import gaussian_octave
from run import ROOT, FRAMES, read_photo

row, col = np.indices((16, 16))
U, V = col - 7.5, row - 7.5
CELL = (row // 4) * 4 + col // 4


def sample_window(gx, gy, x, y, step, angle):
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    px = x + step * (c * U - s * V)
    py = y + step * (s * U + c * V)

    h, w = gx.shape
    if px.min() < 0 or py.min() < 0 or px.max() >= w - 1 or py.max() >= h - 1:
        return None

    left, top = np.floor(px).astype(int), np.floor(py).astype(int)
    dx, dy = px - left, py - top

    def bilinear(image):
        upper = (1 - dx) * image[top, left] + dx * image[top, left + 1]
        lower = (1 - dx) * image[top + 1, left] + dx * image[top + 1, left + 1]
        return (1 - dy) * upper + dy * lower

    ix, iy = bilinear(gx), bilinear(gy)
    magnitude = np.hypot(ix, iy)
    direction = np.degrees(np.arctan2(iy, ix)) % 360
    return magnitude, direction


def describe_point(gx, gy, x, y, step):
    patch = sample_window(gx, gy, x, y, step, 0)
    if patch is None:
        return None

    magnitude, direction = patch
    bins = np.floor(direction / 10 + 0.5).astype(int) % 36
    hist = np.bincount(bins.ravel(), weights=magnitude.ravel(), minlength=36)
    angle = int(np.argmax(hist)) * 10

    rotated = sample_window(gx, gy, x, y, step, angle)
    if rotated is None:
        return None
    magnitude, direction = rotated
    relative = (direction - angle) % 360

    bins = np.floor(relative / 45 + 0.5).astype(int) % 8
    cells = np.zeros((16, 8))
    np.add.at(cells, (CELL, bins), magnitude)
    vector = cells.ravel()
    length = np.linalg.norm(vector)
    if length < 1e-12:
        return None
    return angle, vector / length


def describe(gray, xy, octave_level=None):
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    if octave_level is None:
        octave_level = np.zeros((n, 2), dtype=int)
    octaves, levels = np.asarray(octave_level, dtype=int).T
    angles = np.full(n, np.nan)
    vectors = np.zeros((n, 128))

    sigma0, intervals = 1.6, 3
    base = gaussian(gray, sigma0)
    last = int(octaves.max()) if n else -1
    for octave in range(last + 1):
        if last == 0 and np.all(levels == 0):
            images, sigmas = [base], [sigma0]
        else:
            images, sigmas = gaussian_octave(base, sigma0, intervals)

        for level in np.unique(levels[octaves == octave]):
            gx, gy = sobel(images[level])
            step = sigmas[level] / sigma0
            indices = np.flatnonzero((octaves == octave) & (levels == level))
            for i in indices:
                x, y = xy[i] / (2 ** octave)
                result = describe_point(gx, gy, x, y, step)
                if result is not None:
                    angles[i], vectors[i] = result

        if octave < last:
            base = images[intervals][::2, ::2]

    keep = np.flatnonzero(np.isfinite(angles))
    return keep, angles[keep], vectors[keep]


def main():
    results = ROOT / "results"
    out = results / "descriptors"
    out.mkdir(parents=True, exist_ok=True)
    frames = json.loads((FRAMES / "summary.json").read_text(encoding="utf-8"))["saved"]
    sources = {"harris": "original_frames", "sift": "sift"}

    with (out / "counts.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "detector", "detected", "described", "excluded", "dim"])
        for frame in frames:
            path = FRAMES / frame["file"]
            gray = cv2.cvtColor(read_photo(path), cv2.COLOR_BGR2GRAY).astype(np.float64) / 255
            for name, folder in sources.items():
                source = results / folder / f"{path.stem}_points.csv"
                cols = 6 if name == "sift" else 3
                with source.open(encoding="utf-8", newline="") as data:
                    rows = csv.reader(data)
                    next(rows)
                    points = np.asarray(list(rows), dtype=float).reshape(-1, cols)
                xy = points[:, :2]
                layers = points[:, 3:5] if name == "sift" else None
                keep, angles, desc = describe(gray, xy, layers)

                np.savez(out / f"{path.stem}_{name}.npz", xy=xy[keep],
                         source_index=keep, angle_deg=angles, descriptors=desc)
                writer.writerow([path.name, name, len(points), len(keep),
                                 len(points) - len(keep), desc.shape[1]])
                print(f"{path.name} | {name.upper()} | 검출 {len(points)}개 | 기술자 {desc.shape}")


if __name__ == "__main__":
    main()
