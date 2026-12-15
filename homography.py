import argparse
import csv
import json
from itertools import combinations

import cv2
import numpy as np

from run import FRAMES, ROOT, read_photo


def normalize_points(xy):
    center = xy.mean(axis=0)
    distance = np.linalg.norm(xy - center, axis=1).mean()
    if distance < 1e-12:
        raise ValueError("점이 한 위치에 모여 있습니다.")
    s = np.sqrt(2) / distance
    T = np.array([[s, 0, -s * center[0]],
                  [0, s, -s * center[1]],
                  [0, 0, 1]])
    return (xy - center) * s, T


def dlt(src, dst, normalize=True):
    a, b = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or len(a) < 4:
        raise ValueError("같은 순서의 (x,y) 좌표가 최소 4쌍 필요합니다.")
    if normalize:
        a, Ta = normalize_points(a)
        b, Tb = normalize_points(b)

    n = len(a)
    if n == 4:
        for points in (a, b):
            for i, j, k in combinations(range(4), 3):
                x1, y1 = points[j] - points[i]
                x2, y2 = points[k] - points[i]
                if abs(x1 * y2 - y1 * x2) < 1e-9:
                    raise ValueError("4점 표본이 퇴화했습니다.")

    P = np.column_stack((a, np.ones(n)))
    A = np.zeros((2 * n, 9))
    A[0::2, :3] = P
    A[1::2, 3:6] = P
    A[0::2, 6:] = -b[:, 0:1] * P
    A[1::2, 6:] = -b[:, 1:2] * P

    _, singular, Vt = np.linalg.svd(A, full_matrices=(n == 4))
    if singular[7] <= singular[0] * max(A.shape) * np.finfo(float).eps:
        raise ValueError("독립적인 식이 8개 미만입니다.")
    H = Vt[-1].reshape(3, 3)
    if normalize:
        H = np.linalg.inv(Tb) @ H @ Ta
    if np.linalg.matrix_rank(H) < 3:
        raise ValueError("역행렬이 없는 변환입니다.")
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else np.linalg.norm(H))


def project_points(H, xy):
    p = np.column_stack((xy, np.ones(len(xy))))
    q = p @ H.T
    result = np.full((len(xy), 2), np.inf)
    valid = np.abs(q[:, 2]) > 1e-12
    result[valid] = q[valid, :2] / q[valid, 2:3]
    return result


def reprojection_errors(H, src, dst):
    return np.linalg.norm(project_points(H, src) - dst, axis=1)


def ransac(src, dst, iterations=500, threshold=3.0, seed=42, normalize=True):
    src, dst = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("RANSAC에는 매칭이 4쌍 이상 필요합니다.")
    if iterations < 1 or threshold <= 0:
        raise ValueError("반복 횟수와 허용 오차는 양수여야 합니다.")
    rng = np.random.default_rng(seed)
    best_score = (0, -np.inf)

    for _ in range(iterations):
        ids = rng.choice(len(src), 4, replace=False)
        try:
            candidate = dlt(src[ids], dst[ids], normalize)
        except (ValueError, np.linalg.LinAlgError):
            continue

        err = reprojection_errors(candidate, src, dst)
        inside = err < threshold
        count = int(inside.sum())
        if count < 4:
            continue
        score = (count, -err[inside].mean())
        if score > best_score:
            best_score = score
            H4, inliers4, sample = candidate, inside, ids

    if best_score[0] < 4:
        raise ValueError("유효한 4점 모델을 찾지 못했습니다.")

    H = dlt(src[inliers4], dst[inliers4], normalize)
    errors = reprojection_errors(H, src, dst)
    inliers = errors < threshold
    if inliers.sum() < 4:
        raise ValueError("다시 추정한 H를 지지하는 점이 4쌍 미만입니다.")
    return dict(H=H, H4=H4, sample=sample, inliers4=inliers4, inliers=inliers,
                errors_px=errors)


def draw_result(a, b, src, dst, mask, detector, output):
    left, right = read_photo(a), read_photo(b)
    canvas = np.hstack((left, right))
    n = min(30, len(src))
    order = np.argsort(src[:, 1], kind="stable")
    sample = order[np.linspace(0, len(src) - 1, n, dtype=int)]
    green, red, ink = (136, 247, 74), (75, 83, 255), (37, 25, 15)

    for i in sorted(sample, key=lambda idx: not mask[idx]):
        p = tuple(np.rint(src[i]).astype(int))
        q = tuple(np.rint(dst[i] + [left.shape[1], 0]).astype(int))
        color = green if mask[i] else red
        cv2.line(canvas, p, q, ink, 4, cv2.LINE_AA)
        cv2.line(canvas, p, q, color, 2, cv2.LINE_AA)
        for pt in (p, q):
            cv2.circle(canvas, pt, 8, ink, -1, cv2.LINE_AA)
            if mask[i]:
                cv2.circle(canvas, pt, 5, green, -1, cv2.LINE_AA)
            else:
                cv2.drawMarker(canvas, pt, red, cv2.MARKER_TILTED_CROSS, 13, 3, cv2.LINE_AA)

    bar = np.full((68, canvas.shape[1], 3), ink, dtype=np.uint8)
    label = f"{detector.upper()}   |   {a.stem} -> {b.stem}   |   {n} shown"
    width = canvas.shape[1]
    labels = [(24, label, (255, 255, 255)),
              (width // 2, f"Inliers  {mask.sum()} / {len(src)}", green),
              (3 * width // 4, f"Outliers  {(~mask).sum()} / {len(src)}", red)]
    for x, text, color in labels:
        cv2.putText(bar, text, (x, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
    ok, data = cv2.imencode(".png", np.vstack((bar, canvas)))
    if not ok:
        raise OSError(f"그림을 저장하지 못했습니다. {output.name}")
    output.write_bytes(data.tobytes())


def main(ratio, visualize):
    iterations, threshold, seed = 500, 3.0, 42
    matches = ROOT / "results" / "matches" / f"ratio_{ratio}"
    out = ROOT / "results" / "homography" / f"ratio_{ratio}"
    out.mkdir(parents=True, exist_ok=True)
    frames = json.loads((FRAMES / "summary.json").read_text(encoding="utf-8"))["saved"]
    paths = [FRAMES / f["file"] for f in frames]
    rows = []

    for a, b in zip(paths, paths[1:]):
        for detector in ("harris", "sift"):
            name = f"{a.stem}_{b.stem}_{detector}"
            file = matches / f"{name}.csv"
            if not file.exists():
                raise SystemExit(f"{file.name} 없음. 먼저 py matching.py --ratio {ratio} 실행")
            with file.open(encoding="utf-8", newline="") as stream:
                coords = [[r[k] for k in ("x_a", "y_a", "x_b", "y_b")]
                          for r in csv.DictReader(stream)]
            points = np.asarray(coords, dtype=float).reshape(-1, 4)
            src, dst = points[:, :2], points[:, 2:]
            try:
                model = ransac(src, dst, iterations, threshold, seed)
            except (ValueError, np.linalg.LinAlgError) as error:
                raise SystemExit(f"{name} 추정 실패 | {error}") from error
            mask = model["inliers"]
            count = int(mask.sum())
            mean = model["errors_px"][mask].mean()
            np.savez(out / f"{name}.npz", src=src, dst=dst, **model)
            rows.append([a.name, b.name, detector, ratio, iterations, threshold, seed,
                         len(src), model["inliers4"].sum(), count, len(src) - count,
                         count / len(src), mean])
            print(f"{a.stem} -> {b.stem} | {detector.upper()} | "
                  f"인라이어 {count}/{len(src)} ({count/len(src):.1%}) | 평균 오차 {mean:.2f} px")
            if visualize:
                draw_result(a, b, src, dst, mask, detector, out / f"{name}.png")

    with (out / "counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_a", "image_b", "detector", "ratio", "iterations", "threshold_px",
                         "seed", "matches", "inliers_4pt", "inliers", "outliers",
                         "inlier_ratio", "mean_inlier_error_px"])
        writer.writerows(rows)
    print(f"저장 위치 | {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set 1 인접 사진의 호모그래피 추정")
    parser.add_argument("--ratio", default="0.75", choices=["off", "0.6", "0.75", "0.9"])
    parser.add_argument("--visualize", action="store_true", help="판정 결과 그림도 저장")
    args = parser.parse_args()
    main(args.ratio, args.visualize)
