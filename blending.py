import argparse
import csv

import cv2
import numpy as np
from run import ROOT
from warping import save_png

BANDS = ("0", "10", "50", "200", "full")
TILE_H, TILE_W = 208, 380
INK = (46, 34, 22)


def alpha_line(length, band):
    x = np.arange(length, dtype=np.float32)
    center = (length - 1) / 2
    if band == 0:
        return (x <= center).astype(np.float32)
    if length == 1:
        return np.array([0.5], dtype=np.float32)
    width = length - 1 if band == "full" else min(band, length - 1)
    return np.clip(0.5 + (center - x) / width, 0, 1)


def blend(warped, masks, band=50):
    h, w = masks.shape[1:]
    x = np.arange(w)
    centers = [np.average(x, weights=m.sum(axis=0)) for m in masks]
    order = np.argsort(centers)
    result = np.zeros((h, w, 3), dtype=np.float32)
    used = np.zeros((h, w), dtype=bool)
    joins = []

    for i in order:
        image, mask = warped[i], masks[i]
        new = mask & ~used
        result[new] = image[new]
        overlap = used & mask
        spans = []
        for y in np.flatnonzero(overlap.any(axis=1)):
            edges = np.flatnonzero(np.diff(np.r_[False, overlap[y], False]))
            for start, stop in edges.reshape(-1, 2):
                a = alpha_line(stop - start, band)[:, None]
                left, right = result[y, start:stop], image[y, start:stop]
                result[y, start:stop] = a * left + (1 - a) * right
                spans.append((y, start, stop - 1))
        used |= mask
        if spans:
            joins.append((i, np.array(spans)))

    return np.rint(result).clip(0, 255).astype(np.uint8), order, joins


def comparison_row(panorama, joins, band, detector, rows):
    row = np.full((TILE_H + 6, 128 + (TILE_W + 6) * len(joins), 3), INK, np.uint8)
    label = "Full" if band == "full" else f"{band} px"
    cv2.putText(row, label, (12, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.77,
                (255, 255, 255), 2, cv2.LINE_AA)
    for j, (i, spans) in enumerate(joins):
        y, left, right = spans.T
        center = (left + right) // 2
        ok = right > left
        y0, x0 = y[ok], center[ok]
        gap = np.abs(panorama[y0, x0].astype(float) - panorama[y0, x0 + 1])
        delta = round(float(gap.mean()), 4) if gap.size else ""
        rows.append([detector, band, j + 1, i, (right - left + 1).sum(), len(y0), delta])

        k = int(len(y) * (0.43 if j == 0 else 0.68))
        top, start = max(0, y[k] - TILE_H // 2), max(0, center[k] - TILE_W // 2)
        crop = panorama[top:top+TILE_H, start:start+TILE_W]
        col = 128 + j * (TILE_W + 6)
        row[:crop.shape[0], col:col+crop.shape[1]] = crop
    return row


def comparison_sheet(detector, panels, joins):
    header = np.full((54, panels[0].shape[1], 3), INK, np.uint8)
    labels = [(12, detector.upper())]
    for j, (i, _) in enumerate(joins):
        labels.append((128 + j * (TILE_W + 6), f"Seam {j+1}  /  Add frame {i:03d}"))
    for x, title in labels:
        cv2.putText(header, title, (x, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.67, (205, 230, 250), 2, cv2.LINE_AA)
    return np.vstack([header, *panels])


def main(args):
    sub = f"ratio_{args.ratio}/{args.reference}"
    folder = ROOT / "results" / "warping" / sub
    out = ROOT / "results" / "blending" / sub
    if args.e6:
        out = out / "e6"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for detector in ("harris", "sift"):
        path = folder / f"{detector}.npz"
        if not path.exists():
            raise SystemExit(f"{path} 없음. 먼저 py warping.py --ratio {args.ratio} "
                             f"--reference {args.reference} 실행")
        with np.load(path, allow_pickle=False) as data:
            warped, masks = data["warped"], data["masks"]
            names = data["names"]
        if not masks.any(axis=(1, 2)).all():
            raise SystemExit(f"{detector}에 유효 영역이 없는 사진이 있습니다.")

        panels = []
        for choice in (BANDS if args.e6 else [args.band]):
            band = "full" if choice == "full" else int(choice)
            panorama, order, joins = blend(warped, masks, band)
            filename = f"{detector}_{choice}.png"
            save_png(out / filename, panorama)
            sequence = " -> ".join(names[order])
            h, w = panorama.shape[:2]
            print(f"{filename} | {w} x {h} px | {sequence}")
            if args.e6:
                panels.append(comparison_row(panorama, joins, band, detector, rows))
        if args.e6:
            save_png(out / f"{detector}_comparison.png", comparison_sheet(detector, panels, joins))

    if args.e6:
        with (out / "e6.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["detector", "band_px", "join", "added_frame_index",
                             "overlap_px", "sample_pairs", "mean_center_absdiff"])
            writer.writerows(rows)
    print(f"저장 위치 | {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set 1 파노라마 블렌딩")
    parser.add_argument("--ratio", choices=["off", "0.6", "0.75", "0.9"], default="0.75")
    parser.add_argument("--reference", choices=["first", "middle"], default="middle")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--band", choices=BANDS, default="50", help="블렌딩 폭 (픽셀 또는 full)")
    mode.add_argument("--e6", action="store_true", help="E6 다섯 가지 폭 비교")
    main(parser.parse_args())
