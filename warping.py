import argparse
import csv

import cv2
import numpy as np
from run import ROOT, FRAMES, read_photo


def project(H, x, y):
    z = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    z = np.where(np.abs(z) > 1e-12, z, np.nan)
    u = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / z
    v = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / z
    return u, v


def neighbors(x, y, method):
    if method == "nearest":
        yield np.floor(x + 0.5).astype(int), np.floor(y + 0.5).astype(int), np.ones_like(x)
        return
    if method != "bilinear":
        raise ValueError(method)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = x - x0, y - y0
    yield x0,     y0,     (1 - dx) * (1 - dy)
    yield x0 + 1, y0,     dx * (1 - dy)
    yield x0,     y0 + 1, (1 - dx) * dy
    yield x0 + 1, y0 + 1, dx * dy


def inverse_warp(photo, H, size, method="bilinear"):
    w, h = size
    sh, sw = photo.shape[:2]
    H_inv = np.linalg.inv(H)
    image = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=bool)
    for top in range(0, h, 64):
        bottom = min(top + 64, h)
        y, x = np.ogrid[top:bottom, :w]
        u, v = project(H_inv, x, y)
        eps = 1e-8
        inside = ((u >= -eps) & (u <= sw - 1 + eps) &
                  (v >= -eps) & (v <= sh - 1 + eps))
        mask[top:bottom] = inside
        u = np.clip(u[inside], 0, sw - 1)
        v = np.clip(v[inside], 0, sh - 1)
        color = np.zeros((len(u), 3), dtype=float)
        for ix, iy, weight in neighbors(u, v, method):
            pixels = photo[np.minimum(iy, sh - 1), np.minimum(ix, sw - 1)]
            color += pixels * weight[:, None]
        image[top:bottom][inside] = np.rint(color).astype(np.uint8)
    return image, mask


def forward_warp(photo, H, size, method="nearest"):
    w, h = size
    sh, sw = photo.shape[:2]
    total = np.zeros((h, w, 3), dtype=np.float32)
    weights = np.zeros((h, w), dtype=np.float32)
    for top in range(0, sh, 64):
        bottom = min(top + 64, sh)
        y, x = np.ogrid[top:bottom, :sw]
        u, v = project(H, x, y)
        valid = (u > -1) & (u < w) & (v > -1) & (v < h)
        colors = photo[top:bottom][valid]
        for ix, iy, weight in neighbors(u[valid], v[valid], method):
            ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h) & (weight > 0)
            where = (iy[ok], ix[ok])
            np.add.at(weights, where, weight[ok])
            np.add.at(total, where, colors[ok] * weight[ok, None])
    mask = weights > 0
    np.divide(total, weights[:, :, None], out=total, where=mask[:, :, None])
    return np.rint(total).astype(np.uint8), mask


def save_png(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"저장 실패 {path}")
    path.write_bytes(data.tobytes())


def warp_frames(photos, data, out, detector, visualize):
    names, ref = data["names"], int(data["ref"])
    w, h = data["canvas_size"]
    warped = np.empty((len(names), h, w, 3), dtype=np.uint8)
    masks = np.empty((len(names), h, w), dtype=bool)
    for i, H in enumerate(data["H_canvas"]):
        warped[i], masks[i] = inverse_warp(photos[i], H, (w, h))

    np.savez_compressed(out / f"{detector}.npz", names=names, ref=ref,
                        warped=warped, masks=masks, canvas_size=(w, h))
    if visualize:
        preview = np.zeros((h, w, 3), dtype=np.uint8)
        order = sorted(range(len(names)), key=lambda i: abs(i - ref), reverse=True)
        for i in order:
            preview[masks[i]] = warped[i][masks[i]]
        save_png(out / f"{detector}.png", preview)

    count = masks.sum(axis=0, dtype=np.int32)
    print(f"{detector.upper()} | {w} x {h} px | 유효 {np.count_nonzero(count):,} px"
          f" | 겹침 {np.count_nonzero(count >= 2):,} px")


def inside_quad(corners, size):
    w, h = size
    y, x = np.ogrid[:h, :w]
    inside = np.ones((h, w), dtype=bool)
    cx, cy = corners.mean(axis=0)
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        dx, dy = b - a
        sign = np.sign(dx * (cy - a[1]) - dy * (cx - a[0]))
        inside &= sign * (dx * (y - a[1]) - dy * (x - a[0])) >= -1e-8
    return inside


def compare_e5(photos, data, out, detector, rows):
    names, size = data["names"], data["canvas_size"]
    corners = data["corners"]
    regions = [inside_quad(q, size) for q in corners]
    union = np.logical_or.reduce(regions)
    cx, cy = np.rint(corners[0].mean(axis=0)).astype(int)
    left, top = max(0, cx - 200), max(0, cy - 125)
    figures = []
    for direction, warp in [("forward", forward_warp), ("inverse", inverse_warp)]:
        for method in ("nearest", "bilinear"):
            covered = np.zeros_like(union)
            for i, H in enumerate(data["H_canvas"]):
                image, mask = warp(photos[i], H, size, method)
                covered |= regions[i] & mask
                holes = np.count_nonzero(regions[i] & ~mask)
                rows.append([detector, direction, method, names[i], regions[i].sum(), holes])
                if i == 0:
                    tile = np.full((300, 400, 3), (48, 36, 23), np.uint8)
                    crop = image[top:top+250, left:left+400]
                    tile[50:50+len(crop), :crop.shape[1]] = crop
                    cv2.putText(tile, f"{direction} / {method}", (16, 33),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                    figures.append(tile)
            missing = np.count_nonzero(union & ~covered)
            rows.append([detector, direction, method, "union", union.sum(), missing])
            print(f"{detector.upper()} | {direction} / {method} | 전체 빈 픽셀 {missing:,}개")
    grid = np.vstack([np.hstack(figures[:2]), np.hstack(figures[2:])])
    save_png(out / f"e5_{detector}.png", grid)


def main(args):
    sub = f"ratio_{args.ratio}/{args.reference}"
    folder = ROOT / "results" / "chaining" / sub
    out = ROOT / "results" / "warping" / sub
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for detector in ("harris", "sift"):
        path = folder / f"{detector}.npz"
        if not path.exists():
            raise SystemExit(f"{path} 없음. 먼저 py chaining.py --ratio {args.ratio} "
                             f"--reference {args.reference} 실행")
        with np.load(path, allow_pickle=False) as data:
            photos = [read_photo(FRAMES / f"{name}.jpg") for name in data["names"]]
            if args.e5:
                compare_e5(photos, data, out, detector, rows)
            else:
                warp_frames(photos, data, out, detector, args.visualize)
    if args.e5:
        with (out / "e5.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["detector", "direction", "method", "frame", "area_px", "holes_px"])
            writer.writerows(rows)
    print(f"저장 위치 | {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set 1 워핑 및 E5 빈 픽셀 비교")
    parser.add_argument("--ratio", choices=["off", "0.6", "0.75", "0.9"], default="0.75")
    parser.add_argument("--reference", choices=["middle", "first"], default="middle")
    parser.add_argument("--visualize", action="store_true", help="워핑 결과 미리보기 저장")
    parser.add_argument("--e5", action="store_true", help="E5 비교 실험만 실행")
    main(parser.parse_args())
