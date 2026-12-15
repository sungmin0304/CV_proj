from functools import cache as memoize

import cv2
import numpy as np
from homography import project_points
from run import ROOT, read_photo
from warping import save_png

from .common import (
    BLUE,
    DETECTORS,
    GREEN,
    ITERATIONS,
    MUTED,
    RATIO,
    RED,
    SEED,
    THRESHOLD,
    estimate,
    figure,
    frame_features,
    frame_list,
    label,
    matched_points,
    output_dir,
    save_csv,
)

STEPS = (5, 15, 30, 60)


def interval_inputs():
    groups, paths, sizes = {}, {}, set()
    for step in STEPS:
        folder = ROOT / f"set1_every{step}"
        frames = frame_list(folder)
        ids = [int(f["src_frame"]) for f in frames]
        if ids[0] != 0 or any(b - a != step for a, b in zip(ids, ids[1:])):
            raise SystemExit(f"{folder.name}의 원본 프레임 간격을 확인하세요.")
        groups[step] = ids
        for i, f in zip(ids, frames):
            path = folder / f["file"]
            sizes.add((f["width"], f["height"]))
            if i in paths and path.read_bytes() != paths[i].read_bytes():
                if not np.array_equal(read_photo(path), read_photo(paths[i])):
                    raise SystemExit(f"원본 {i}번 프레임의 픽셀이 폴더마다 다릅니다.")
            paths.setdefault(i, path)
        print(f"{folder.name} | {len(frames)}장 | 원본 {ids[0]} -> {ids[-1]}")
    if len(sizes) != 1:
        raise SystemExit("E7 네 폴더의 추출 해상도를 통일하세요.")
    common = sorted(set.intersection(*(set(ids) for ids in groups.values())))
    if len(common) < 2:
        raise SystemExit("네 간격에 공통인 시작점과 끝점이 필요합니다.")
    return groups, paths, sizes.pop(), common[-1]


def reference_path(end):
    return [0] + list(range(120, end - 60, 120)) + [end]


def chain(ids, models):
    H = np.eye(3)
    for a, b in zip(ids, ids[1:]):
        step = models[a, b]
        if step is None:
            raise ValueError(f"missing_{a}_{b}")
        H = step @ H
        scale = np.linalg.norm(H)
        if not np.isfinite(scale) or scale < 1e-14:
            raise ValueError("invalid_chain")
        H /= scale
    return H


def endpoint_error(ids, models, size):
    anchor = reference_path(ids[-1])
    if anchor == ids:
        return None, "same_path"
    try:
        fitted = chain(ids, models)
        baseline = chain(anchor, models)
        loop = fitted @ np.linalg.inv(baseline)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return None, str(exc)
    w, h = size
    x, y = np.meshgrid(np.linspace(0, w - 1, 5), np.linspace(0, h - 1, 5))
    grid = np.column_stack((x.ravel(), y.ravel()))
    depth = grid @ loop[2, :2] + loop[2, 2]
    if depth.min() <= 0 <= depth.max():
        return None, "projection_pole"
    residual = np.linalg.norm(project_points(loop, grid) - grid, axis=1)
    if not np.isfinite(residual).all():
        return None, "invalid_projection"
    return float(residual.mean()), "ok"


def draw(out, rows, counts, common):
    img = figure("E7   /   Frame interval", f"Set 1    /    Common end = source frame {common}", 985)
    img[98:149, 24:-24] = (245, 240, 234)
    starts = [34, 180, 304, 419, 542, 682, 1010, 1140, 1364]
    for x, name in zip(starts, ["Detector", "Step", "Pairs", "Failed", "Mean", "Inliers / pair", "End", "End drift", "Common drift"]):
        label(img, x, 132, name)
    top = max(1, max(max(v) for v in counts))
    for k, (row, values) in enumerate(zip(rows, counts)):
        d, step, pairs, failed, mean, end, drift, _, both = row[:9]
        y = 206 + k * 86
        color = BLUE if d == "Harris" else GREEN
        for x, s in zip(starts[:5], [d, step, pairs, failed, f"{mean:.1f}"]):
            label(img, x, y, s, 0.71, color)
        left, base = 682, y + 12
        img[base - 48:base + 1, left:left + 288] = (248, 246, 243)
        xs = np.linspace(left + 4, left + 284, len(values)).astype(int)
        pts = np.column_stack((xs, base - np.rint(46 * np.array(values) / top))).astype(np.int32)
        cv2.polylines(img, [pts], False, color, 2, cv2.LINE_AA)
        for xx, yy in pts:
            cv2.circle(img, (int(xx), int(yy)), 2 if yy < base else 4, color if yy < base else RED, -1)
        label(img, 1010, y, end)
        for x, value in [(1140, drift), (1364, both)]:
            text = "N/A" if value is None else f"{value:.2f} px"
            label(img, x, y, text, 0.7, RED if value is None else color, 190)
        img[y + 36:y + 37, 28:-28] = (230, 225, 217)
    label(img, 32, 896, f"Lines show consecutive pairs from the first to the last frame. Same vertical scale (0 to {top}). Failed pairs count as zero.", 0.63, MUTED, 1520)
    label(img, 32, 945, "Drift = mean loop error on a 5 x 5 grid against a separate path with longer steps. No ground truth. N/A = unavailable.", 0.63, MUTED, 1520)
    save_png(out / "comparison.png", img)


def e7():
    groups, paths, size, common = interval_inputs()
    out = output_dir("e7")
    @memoize
    def get(i):
        print(f"원본 {i} | 특징점 계산", flush=True)
        return frame_features(paths[i])

    models = {d: {} for d in DETECTORS}
    pair_rows, refs, scores, counts = [], [], [], []
    jobs = [("experiment", step, ids) for step, ids in groups.items()]
    ends = sorted({common} | {v[-1] for v in groups.values()})
    jobs.extend(("reference", end, reference_path(end)) for end in ends)
    cache = {}
    for kind, key, ids in jobs:
        for j, (a, b) in enumerate(zip(ids, ids[1:])):
            print(f"{kind} {key} | {j + 1}/{len(ids) - 1} | {a} -> {b}", flush=True)
            for d in DETECTORS:
                if (d, a, b) not in cache:
                    src, dst = matched_points(get(a)[d], get(b)[d])
                    try:
                        fit = estimate(src, dst)
                        H = fit["H"]
                        n, status = int(fit["inliers"].sum()), "ok"
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        H, n, status = None, 0, str(exc)
                    models[d][a, b] = H
                    cache[d, a, b] = (len(src), n, n / len(src) if len(src) else None, status)
                stats = cache[d, a, b]
                row = [key, j, d, a, b, *stats, RATIO, ITERATIONS, THRESHOLD, SEED]
                (pair_rows if kind == "experiment" else refs).append(row)
        if kind == "experiment":
            save_csv(out / "pairs.csv", ["interval", *PAIR_FIELDS], pair_rows)
    get.cache_clear()
    save_csv(out / "reference.csv", ["target_src", *PAIR_FIELDS], refs)
    for d in DETECTORS:
        for step, ids in groups.items():
            series = [cache[d, a, b][1] for a, b in zip(ids, ids[1:])]
            drift, status = endpoint_error(ids, models[d], size)
            shared, state = endpoint_error(ids[:ids.index(common) + 1], models[d], size)
            scores.append([d, step, len(series), series.count(0), np.mean(series), ids[-1], drift,
                           common, shared, status, state, min(series), max(series)])
            counts.append(series)
    save_csv(out / "scores.csv", ["detector", "interval", "pairs", "failed_pairs", "mean_inliers",
             "last_src", "last_drift_px", "common_src", "common_drift_px", "last_status",
             "common_status", "min_inliers", "max_inliers"], scores)
    draw(out, scores, counts, common)
    print(f"저장 위치 | {out}")


PAIR_FIELDS = ["pair", "detector", "src_a", "src_b", "matches", "inliers", "inlier_ratio",
               "status", "ratio", "iterations", "threshold_px", "seed"]


if __name__ == "__main__":
    e7()
