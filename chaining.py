import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from homography import project_points
from run import ROOT, FRAMES


def chain_homographies(pairwise, ref):
    n = len(pairwise) + 1
    if not 0 <= ref < n:
        raise ValueError("기준 사진 번호를 확인하세요.")
    H_ref = np.empty((n, 3, 3), dtype=float)
    H_ref[ref] = np.eye(3)

    for i in range(ref - 1, -1, -1):
        H_ref[i] = H_ref[i + 1] @ pairwise[i]

    for i in range(ref + 1, n):
        H_ref[i] = H_ref[i - 1] @ np.linalg.inv(pairwise[i - 1])

    if not np.isfinite(H_ref).all() or np.any(np.abs(H_ref[:, 2, 2]) < 1e-12):
        raise ValueError("유한한 좌표로 연결할 수 없는 변환입니다.")
    return H_ref / H_ref[:, 2:3, 2:3]


def make_canvas(H_ref, sizes):
    if len(H_ref) != len(sizes):
        raise ValueError("사진 크기와 변환 행렬의 개수가 다릅니다.")
    corners = []
    for H, (w, h) in zip(H_ref, sizes):
        xy = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=float)
        denom = xy @ H[2, :2] + H[2, 2]
        if denom.min() <= 1e-12:
            raise ValueError("사진이 무한대로 뻗습니다. 기준 사진과 입력 H를 확인하세요.")
        corners.append(project_points(H, xy))

    corners = np.asarray(corners)
    lo = np.floor(corners.min(axis=(0, 1))).astype(np.int64)
    hi = np.ceil(corners.max(axis=(0, 1))).astype(np.int64)
    size = hi - lo + 1

    T = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]], dtype=float)
    return T, T @ H_ref, size, corners - lo


def area_ratio(quad, size):
    x, y = quad.T
    area = 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))
    w, h = size
    return area / ((w - 1) * (h - 1))


def draw_layout(layouts, ref, dest):
    ink, muted = (55, 43, 21), (109, 91, 71)
    colors = [(184, 90, 41), (110, 118, 4), (45, 94, 187)]
    view = np.full((1180, 1440, 3), (248, 249, 249), dtype=np.uint8)

    def label(text, x, y, scale, color=ink, center=False):
        font = cv2.FONT_HERSHEY_SIMPLEX
        if center:
            x -= cv2.getTextSize(text, font, scale, 2)[0][0] // 2
        cv2.putText(view, text, (int(x), int(y)), font, scale, color, 2, cv2.LINE_AA)

    label("Frame placement", 56, 65, 1.25)
    label(f"Reference  {ref:03d}     /     Same scale", 899, 60, 0.76, muted)
    largest = np.max([size for _, size, _ in layouts], axis=0)
    scale = min(1310 / largest[0], 421 / largest[1])
    for j, (detector, size, corners) in enumerate(layouts):
        top = 116 + j * 525
        label(detector.upper(), 57, top + 22, 0.89)
        label(f"{size[0]} x {size[1]} px", 266, top + 22, 0.80, muted)
        extent = np.rint((size - 1) * scale).astype(int)
        start = np.array([720, top + 272]) - extent // 2
        cv2.rectangle(view, tuple(start), tuple(start + extent), (184, 179, 167), 1)
        shapes = np.rint(corners * scale + start).astype(np.int32)
        for i, q in enumerate(shapes):
            color = colors[i % len(colors)]
            fill = view.copy()
            cv2.fillConvexPoly(fill, q, color)
            view[:] = (0.88 * view + 0.12 * fill + 0.5).astype(np.uint8)
        for i, q in enumerate(shapes):
            color = colors[i % len(colors)]
            cv2.polylines(view, [q], True, color, 4 if i == ref else 3, cv2.LINE_AA)
            for point in q:
                cv2.circle(view, tuple(point), 5, color, -1, cv2.LINE_AA)
            cx, cy = q.mean(axis=0).astype(int)
            label(f"{i:03d}", cx, cy + 9, 0.76, color, center=True)

    ok, data = cv2.imencode(".png", view)
    if not ok:
        raise OSError("배치도를 저장할 수 없습니다.")
    dest.write_bytes(data.tobytes())


def main(ratio, reference, visualize):
    frames = json.loads((FRAMES / "summary.json").read_text(encoding="utf-8"))["saved"]
    names = [Path(f["file"]).stem for f in frames]
    sizes = [(f["width"], f["height"]) for f in frames]
    ref = len(names) // 2 if reference == "middle" else 0
    folder = ROOT / "results" / "homography" / f"ratio_{ratio}"
    out = ROOT / "results" / "chaining" / f"ratio_{ratio}" / reference
    out.mkdir(parents=True, exist_ok=True)
    rows, layouts = [], []

    for detector in ("harris", "sift"):
        pairwise = []
        for a, b in zip(names, names[1:]):
            path = folder / f"{a}_{b}_{detector}.npz"
            if not path.exists():
                raise SystemExit(f"{path.name} 없음. 먼저 py homography.py --ratio {ratio} 실행")
            with np.load(path, allow_pickle=False) as data:
                pairwise.append(data["H"])

        H_ref = chain_homographies(pairwise, ref)
        T, H_canvas, size, corners = make_canvas(H_ref, sizes)
        np.savez(out / f"{detector}.npz", names=names, ref=ref, H_ref=H_ref,
                 T=T, H_canvas=H_canvas, canvas_size=size, corners=corners)
        for i, name in enumerate(names):
            stretch = area_ratio(corners[i], sizes[i])
            rows.append([detector, names[ref], name, size[0], size[1], stretch])
        layouts.append((detector, size, corners))
        print(f"{detector.upper()} | 기준 {names[ref]} | 캔버스 {size[0]} x {size[1]} px")

    with (out / "layout.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["detector", "reference", "frame", "width", "height", "area_ratio"])
        writer.writerows(rows)
    if visualize:
        draw_layout(layouts, ref, out / "layout.png")
    print(f"저장 위치 | {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set 1 사진을 한 좌표계로 연결")
    parser.add_argument("--ratio", choices=["off", "0.6", "0.75", "0.9"], default="0.75")
    parser.add_argument("--reference", choices=["first", "middle"], default="middle")
    parser.add_argument("--visualize", action="store_true", help="사진별 배치도도 저장")
    args = parser.parse_args()
    main(args.ratio, args.reference, args.visualize)
