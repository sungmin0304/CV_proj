from pathlib import Path

import cv2
import numpy as np
from blending import blend
from homography import project_points
from run import ROOT, read_photo
from warping import inverse_warp, save_png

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
    base_matches,
    estimate,
    figure,
    frame_list,
    label,
    layout,
    load_checkpoints,
    output_dir,
    save_csv,
    warp_all,
)

GOLD, CYAN = (0, 220, 255), (255, 245, 0)


def overlay(first, second, H, checks, predicted):
    h, w = second.shape[:2]
    view = second.copy()
    overlap = None
    if H is not None:
        warped, mask = inverse_warp(first, H, (w, h), method="bilinear")
        overlap = int(mask.sum())
        view[mask] = np.rint((warped[mask].astype(float) + second[mask]) / 2).astype(np.uint8)
    for k, (goal, guess) in enumerate(zip(checks[:, 2:], predicted), 1):
        p = tuple(np.rint(goal).astype(int))
        if np.isfinite(guess).all():
            q = tuple(np.clip(np.rint(guess), -1000000, 1000000).astype(int))
            cv2.line(view, p, q, (12, 12, 12), 5, cv2.LINE_AA)
            cv2.line(view, p, q, (245, 245, 245), 2, cv2.LINE_AA)
            cv2.drawMarker(view, q, (10, 10, 10), cv2.MARKER_CROSS, 21, 5, cv2.LINE_AA)
            cv2.drawMarker(view, q, CYAN, cv2.MARKER_CROSS, 21, 3, cv2.LINE_AA)
        cv2.circle(view, p, 8, (20, 20, 20), 5, cv2.LINE_AA)
        cv2.circle(view, p, 8, GOLD, 3, cv2.LINE_AA)
        origin = (int(min(w - 45, p[0] + 12)), int(max(22, p[1] - 11)))
        cv2.putText(view, f"P{k}", origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(view, f"P{k}", origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, GOLD, 2, cv2.LINE_AA)
    return view, overlap


def panorama(out, detector, frames, photos, pairs):
    if any(H is None for H in pairs):
        return "no_model", None, None
    try:
        H, size, _ = layout(frames, pairs, len(frames) // 2)
    except (ValueError, np.linalg.LinAlgError) as exc:
        print(f"{detector} | 캔버스 계산 실패 | {exc}")
        return "layout_failed", None, None
    try:
        warped, masks = warp_all(photos, H, size)
        result, _, joins = blend(warped, masks, band=50)
    except (ValueError, np.linalg.LinAlgError) as exc:
        print(f"{detector} | 워핑 또는 블렌딩 실패 | {exc}")
        return "warp_failed", *size
    save_png(out / f"{detector.lower()}_panorama.png", result)
    return ("rendered" if len(joins) == len(frames) - 1 else "incomplete_overlap"), *size


def draw(out, records, states):
    w = max(1280, max(r["view"].shape[1] for r in records))
    heights = [max(340, r["view"].shape[0]) + 95 for r in records]
    img = figure("E9   /   Set 2 parallax", "Gold ring = manual point    /    Cyan cross = projection",
                 185 + sum(heights), w + 504)
    top = 106
    for record, block in zip(records, heights):
        d, view = record["d"], record["view"]
        h, width = view.shape[:2]
        left = 26 + (w - width) // 2
        img[top:top + h, left:left + width] = view
        x = w + 56
        label(img, x, top + 28, f"{d}    /    {record['pair']}", 0.83, BLUE, 410)
        n = record["inliers"]
        matches = record["n"]
        text = f"{n} / {matches} inliers" if n is not None else f"No model   /   {matches} matches"
        label(img, x, top + 71, text, 0.74, MUTED, 410)
        label(img, x, top + 111, "Point      Error in pixels", 0.66)
        for j, err in enumerate(record["errors"]):
            value = f"{err:.2f}" if np.isfinite(err) else "N/A"
            y = top + 148 + 35 * j
            label(img, x, y, f"P{j + 1}", 0.71)
            label(img, x + 130, y, value, 0.68, RED if j == record["worst"] else BLUE, 267)
        mean = record["mean"]
        text = "N/A" if mean is None else f"{mean:.2f} px"
        label(img, x, top + 333, f"Mean    {text}", 0.8, GREEN, 405)
        label(img, 31, top + block - 43, f"{d} panorama    /    {states[d][0]}    /    Pair view    /    {record['status']}", 0.69, MUTED, w - 15)
        img[top + block - 18:top + block - 16, 26:-26] = (239, 233, 224)
        top += block
    label(img, 30, top + 31, "The pair view shows a 50/50 overlay within the overlap. If no model exists, only the target frame and manual points appear.", 0.69, MUTED, w + 436)
    save_png(out / "comparison.png", img)


def e9():
    folder = ROOT / "set2_frames"
    frames = frame_list(folder)
    checks = load_checkpoints(frames, "checkpoints_set2.json")
    out = output_dir("e9")
    photos = [read_photo(folder / f["file"]) for f in frames]
    names = [Path(f["file"]).stem for f in frames]
    pairs = {d: [] for d in DETECTORS}
    points, rows, records = [], [], []
    for i, d, src, dst in base_matches(frames, folder):
        pair = f"{i}-{i + 1}"
        pts = checks[pair]
        try:
            fit = estimate(src, dst)
            H = fit["H"]
            n = int(fit["inliers"].sum())
            auto = float(fit["errors_px"][fit["inliers"]].mean())
            predicted = project_points(H, pts[:, :2])
            status = "ok" if np.isfinite(predicted).all() else "invalid_projection"
        except (ValueError, np.linalg.LinAlgError) as exc:
            print(f"{pair} {d} | H 추정 실패 | {exc}")
            H = n = auto = None
            predicted = np.full((5, 2), np.nan)
            status = "no_model"
        pairs[d].append(H)
        errors = np.linalg.norm(predicted - pts[:, 2:], axis=1)
        mean, worst = None, None
        if np.isfinite(errors).all():
            mean, worst = float(errors.mean()), int(np.argmax(errors))
        for j, (p, q, error) in enumerate(zip(pts, predicted, errors)):
            fields = [*q, *(q - p[2:]), error] if np.isfinite(error) else [None] * 5
            points.append([d, pair, j + 1, *p, *fields, status])
        view, coverage = overlay(photos[i], photos[i + 1], H, pts, predicted)
        records.append(dict(d=d, pair=pair, n=len(src), inliers=n, view=view, errors=errors,
                            mean=mean, worst=worst, status=status))
        rows.append([d, names[i], names[i + 1], len(src), n, n / len(src) if n else None, auto, mean,
                     worst + 1 if worst is not None else None, coverage, RATIO, ITERATIONS, THRESHOLD, SEED, status])
        print(f"{d} | {pair} | 수동점 평균 오차", "계산 불가" if mean is None else f"{mean:.2f} px")
    states = {d: panorama(out, d, frames, photos, pairs[d]) for d in DETECTORS}
    save_csv(out / "scores.csv", ["detector", "frame_a", "frame_b", "matches", "inliers", "inlier_ratio",
             "mean_inlier_px", "mean_checkpoint_px", "worst_point", "overlap_in_frame_b_px", "ratio",
             "iterations", "threshold_px", "seed", "model_status", "panorama_status", "width", "height"],
             [row + list(states[row[0]]) for row in rows])
    save_csv(out / "points.csv", ["detector", "pair", "point", "x_a", "y_a", "x_b", "y_b",
             "pred_x", "pred_y", "dx", "dy", "error_px", "model_status"], points)
    draw(out, records, states)
    print(f"저장 위치 | {out}")


if __name__ == "__main__":
    e9()
