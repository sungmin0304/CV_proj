import argparse
import csv
import json

import cv2
import numpy as np
from run import ROOT, FRAMES, read_photo


def nearest_two(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    best = np.full(len(a), -1, dtype=int)
    first = np.full(len(a), np.inf)
    second = np.full(len(a), np.inf)
    if len(b) == 0:
        return best, first, second

    b2 = np.sum(b * b, axis=1)
    for start in range(0, len(a), 256):
        block = a[start:start + 256]
        a2 = np.sum(block * block, axis=1, keepdims=True)
        dist2 = a2 + b2 - 2 * (block @ b.T)
        np.maximum(dist2, 0, out=dist2)

        rows = np.arange(len(block))
        nearest = np.argmin(dist2, axis=1)
        best[start + rows] = nearest
        first[start + rows] = np.sqrt(dist2[rows, nearest])

        dist2[rows, nearest] = np.inf
        second[start + rows] = np.sqrt(dist2.min(axis=1))

    return best, first, second


def match_descriptors(a, b, ratio=0.75, return_distances=False):
    best, d1, d2 = nearest_two(a, b)
    if ratio is None:
        keep = best >= 0
    else:
        keep = np.isfinite(d2) & (d1 < ratio * d2)
    matches = np.column_stack((np.flatnonzero(keep), best[keep]))
    if return_distances:
        return matches, d1[keep], d2[keep]
    return matches


def draw_matches(path_a, path_b, left, right, detector, setting, dest):
    a, b = read_photo(path_a), read_photo(path_b)
    canvas = np.hstack((a, b))
    n = min(30, len(left))
    order = np.argsort(left[:, 1], kind="stable")
    sample = order[np.linspace(0, len(left) - 1, n, dtype=int)]
    colors = [(40, 227, 255), (241, 219, 45), (173, 135, 255)]
    for k, i in enumerate(sample):
        p = tuple(np.rint(left[i]).astype(int))
        q = tuple(np.rint(right[i] + [a.shape[1], 0]).astype(int))
        color = colors[k % len(colors)]
        cv2.line(canvas, p, q, (30, 22, 12), 4, cv2.LINE_AA)
        cv2.line(canvas, p, q, color, 2, cv2.LINE_AA)
        for center in (p, q):
            cv2.circle(canvas, center, 7, (30, 22, 12), -1, cv2.LINE_AA)
            cv2.circle(canvas, center, 5, color, -1, cv2.LINE_AA)

    header = np.full((68, canvas.shape[1], 3), (49, 36, 20), dtype=np.uint8)
    label = f"{detector.upper()}   |   {path_a.stem}  ->  {path_b.stem}"
    note = f"Ratio {setting}    |    Showing {n} of {len(left)} tentative matches"
    cv2.putText(header, label, (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.95,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(header, note, (a.shape[1] + 24, 44), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (196, 235, 240), 2, cv2.LINE_AA)
    ok, data = cv2.imencode(".png", np.vstack((header, canvas)))
    if not ok:
        raise OSError(f"그림을 저장할 수 없습니다. {dest}")
    dest.write_bytes(data.tobytes())


def load_features(path, detector):
    file = ROOT / "results" / "descriptors" / f"{path.stem}_{detector}.npz"
    if not file.exists():
        raise SystemExit(f"{file.name} 파일이 없습니다. 먼저 py descriptor.py 를 실행하세요.")
    with np.load(file, allow_pickle=False) as data:
        return data["xy"], data["descriptors"]


def run_matching(setting, visualize):
    ratio = None if setting == "off" else float(setting)
    frames = json.loads((FRAMES / "summary.json").read_text(encoding="utf-8"))["saved"]
    paths = [FRAMES / frame["file"] for frame in frames]
    out = ROOT / "results" / "matches" / f"ratio_{setting}"
    out.mkdir(parents=True, exist_ok=True)
    summary = []

    for a, b in zip(paths, paths[1:]):
        for detector in ("harris", "sift"):
            xy_a, desc_a = load_features(a, detector)
            xy_b, desc_b = load_features(b, detector)
            pairs, d1, d2 = match_descriptors(desc_a, desc_b, ratio, return_distances=True)
            left = xy_a[pairs[:, 0]]
            right = xy_b[pairs[:, 1]]

            name = f"{a.stem}_{b.stem}_{detector}"
            table = np.column_stack((pairs, left, right, d1, d2))
            np.savetxt(out / f"{name}.csv", table, delimiter=",", comments="",
                       header="index_a,index_b,x_a,y_a,x_b,y_b,d1,d2",
                       fmt=("%d", "%d", "%d", "%d", "%d", "%d", "%.17g", "%.17g"))
            summary.append([a.name, b.name, detector, setting, len(desc_a), len(desc_b), len(pairs)])
            print(f"{a.stem} -> {b.stem} | {detector.upper()} | 매칭 후보 {len(pairs)}쌍")
            if visualize:
                draw_matches(a, b, left, right, detector, setting, out / f"{name}.png")

    with (out / "counts.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_a", "image_b", "detector", "ratio", "desc_a", "desc_b", "matches"])
        writer.writerows(summary)
    print(f"저장 위치 | {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set 1 기술자 최근접 매칭과 비율 검사")
    parser.add_argument("--ratio", default="0.75", choices=["off", "0.6", "0.75", "0.9"])
    parser.add_argument("--visualize", action="store_true", help="매칭 그림도 저장")
    args = parser.parse_args()
    run_matching(args.ratio, args.visualize)
