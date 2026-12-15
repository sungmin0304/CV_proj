from pathlib import Path

import cv2
import numpy as np
from chaining import area_ratio, chain_homographies, make_canvas
from warping import save_png

from .common import (
    BLUE,
    GREEN,
    ITERATIONS,
    MUTED,
    RATIO,
    RED,
    SEED,
    THRESHOLD,
    figure,
    frame_list,
    label,
    output_dir,
    save_csv,
    set1_geometry,
)


def measure(pairs, sizes, ref):
    ratios = [None] * len(sizes)
    if any(H is None for H in pairs):
        return ratios, None, None, "missing_pair"
    try:
        matrices = chain_homographies(pairs, ref)
    except (ValueError, np.linalg.LinAlgError):
        return ratios, None, None, "invalid_chain"
    for i, (H, size) in enumerate(zip(matrices, sizes)):
        try:
            _, _, _, quad = make_canvas([H], [size])
            ratios[i] = float(area_ratio(quad[0], size))
        except ValueError:
            continue
    if None in ratios:
        return ratios, None, None, "unbounded"
    _, _, size, corners = make_canvas(matrices, sizes)
    return ratios, tuple(map(int, size)), corners, "ok"


def draw(out, results):
    img = figure("E8   /   Reference frame", "Set 1    /    Same scale across all finite layouts", 1140)
    sizes = [size for _, _, _, size, _, _ in results if size]
    scale = min((min(700 / w, 282 / h) for w, h in sizes), default=1.0)
    for k, (detector, ref, ratios, size, corners, status) in enumerate(results):
        x, y = 30 + (k % 2) * 786, 99 + (k // 2) * 472
        img[y:y + 445, x:x + 753] = (250, 248, 246)
        title = "First" if ref == 0 else "Middle"
        label(img, x + 18, y + 38, f"{detector}   /   {title}   /   frame {ref:03d}", 0.78)
        if size is None:
            label(img, x + 20, y + 170, "No finite layout     /     " + status, 0.77, RED, 710)
        else:
            w, h = size
            label(img, x + 18, y + 76, f"{w:,} x {h:,} px     /     {w * h:,} pixels", 0.68, MUTED, 714)
            extent = np.rint((np.array(size) - 1) * scale).astype(int)
            origin = np.array([x + 376, y + 238]) - extent // 2
            cv2.rectangle(img, tuple(origin), tuple(origin + extent), (194, 186, 177), 1)
            for i, quad in enumerate(corners):
                color = BLUE if i == 0 else (RED if i == len(corners) - 1 else GREEN)
                points = (np.rint(quad * scale) + origin).astype(np.int32)
                cv2.polylines(img, [points], True, color, 4 if i == ref else 2, cv2.LINE_AA)
        for dx, name, val, color in [(18, "First", ratios[0], BLUE), (383, "Last", ratios[-1], RED)]:
            number = "N/A" if val is None else f"{val:.3f} x"
            label(img, x + dx, y + 421, f"{name} area   {number}", 0.72, color, 350)
    label(img, 34, 1071, "Blue = first frame.    Red = last frame.    The thick outline marks the reference frame.", 0.7, MUTED)
    label(img, 34, 1111, "Area ratio = projected quadrilateral area / original area. A value of 1.0 means no net area change.", 0.68, MUTED)
    save_png(out / "comparison.png", img)


def e8():
    frames, out = frame_list(), output_dir("e8")
    sizes = [(f["width"], f["height"]) for f in frames]
    names = [Path(f["file"]).stem for f in frames]
    rows, details, results = [], [], []
    for detector, pairs in set1_geometry(frames).items():
        for mode, ref in [("first", 0), ("middle", len(frames) // 2)]:
            ratios, size, corners, status = measure(pairs, sizes, ref)
            results.append((detector, ref, ratios, size, corners, status))
            w, h = size or (None, None)
            maximum = max(ratios[0], ratios[-1]) if None not in (ratios[0], ratios[-1]) else None
            rows.append([detector, mode, names[ref], ratios[0], ratios[-1], maximum, w, h,
                         w * h if size else None, RATIO, ITERATIONS, THRESHOLD, SEED, status])
            for name, r in zip(names, ratios):
                details.append([detector, mode, names[ref], name, r, status])
            desc = f"{w} x {h} px" if size else status
            print(f"{detector} | {mode} | {desc}")
    save_csv(out / "scores.csv", ["detector", "reference", "ref_frame", "first_area_ratio", "last_area_ratio",
             "max_end_ratio", "canvas_width", "canvas_height", "canvas_area_px", "ratio", "iterations",
             "threshold_px", "seed", "status"], rows)
    save_csv(out / "frames.csv", ["detector", "reference", "ref_frame", "frame", "area_ratio", "layout_status"], details)
    draw(out, results)
    print(f"저장 위치 | {out}")


if __name__ == "__main__":
    e8()
