from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from run import FRAMES, read_photo
from warping import compare_e5, save_png

from .common import (
    BLUE,
    ITERATIONS,
    MUTED,
    RATIO,
    RED,
    SEED,
    THRESHOLD,
    check_canvas,
    figure,
    frame_list,
    label,
    layout,
    output_dir,
    save_csv,
    set1_geometry,
)


def e5():
    frames, out = frame_list(), output_dir("e5")
    photos = [read_photo(FRAMES / f["file"]) for f in frames]
    ref = len(frames) // 2
    img = figure("E5   /   Warp coverage", "Set 1    /    Middle reference    /    Holes inside the union", 1080, 1700)
    scores = []
    for j, (detector, pairs) in enumerate(set1_geometry(frames).items()):
        x = 34 + j * 833
        label(img, x, 125, detector, 0.92)
        try:
            H, size, corners = layout(frames, pairs, ref)
            check_canvas(size, len(photos))
        except (ValueError, np.linalg.LinAlgError) as exc:
            print(f"{detector} | {exc}")
            label(img, x, 202, "Layout unavailable", 0.76, RED)
            scores.append([detector, None, None, "union", None, None, None, ref, RATIO, ITERATIONS, THRESHOLD, SEED, str(exc)])
            continue
        data = dict(names=[Path(f["file"]).stem for f in frames], canvas_size=size,
                    corners=corners, H_canvas=H)
        records = []
        with TemporaryDirectory() as temp:
            compare_e5(photos, data, Path(temp), detector, records)
            buf = (Path(temp) / f"e5_{detector}.png").read_bytes()
            crop = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
        img[400:1000, x:x + 800] = crop
        img[150:200, x:x + 800] = (245, 240, 234)
        for offset, title in [(12, "Method"), (350, "Area"), (522, "Holes"), (682, "Rate")]:
            label(img, x + offset, 183, title)
        y = 237
        for d, direction, method, name, area, holes in records:
            rate = holes / area if area else None
            scores.append([d, direction, method, name, area, holes, rate, ref, RATIO, ITERATIONS, THRESHOLD, SEED, "ok"])
            if name == "union":
                label(img, x + 12, y, f"{direction} / {method}", 0.69)
                label(img, x + 350, y, f"{area:,}", 0.66, MUTED, 158)
                label(img, x + 522, y, f"{holes:,}", 0.66, BLUE, 148)
                label(img, x + 682, y, "N/A" if rate is None else f"{rate:.3%}", 0.6, BLUE, 111)
                y += 46
    label(img, 34, 1050, "Crops show the same part of the first frame within each detector. Black margins outside the projected frames are excluded.", 0.67, MUTED, 1620)
    save_csv(out / "scores.csv", ["detector", "direction", "method", "frame", "area_px", "holes_px",
             "hole_fraction", "reference_index", "ratio", "iterations", "threshold_px", "seed", "status"], scores)
    save_png(out / "comparison.png", img)
    print(f"저장 위치 | {out}")


if __name__ == "__main__":
    e5()
